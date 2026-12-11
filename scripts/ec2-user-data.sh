#!/bin/bash
# EC2 user data (runs once as root at first boot, Ubuntu 24.04).
# Installs Docker + Jenkins + Kaggle CLI and creates two Jenkins jobs:
#   pdc-a2-pipeline   : GitHub webhook -> retrain -> gate -> deploy (Part II)
#   pdc-a2-bootstrap  : run once by hand -> first full training -> first deploy (Part I)
# Progress log: /var/log/pdc-setup.log  (also visible in EC2 "Get system log")
exec > >(tee -a /var/log/pdc-setup.log > /dev/console) 2>&1
set -euxo pipefail
REPO=https://github.com/Nabeel-Ahmad07/pdc-a2-fa23-bcs-140
export DEBIAN_FRONTEND=noninteractive

# --- swap (Docker build of torch + Jenkins + app on a small VM)
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

rm -f /etc/apt/sources.list.d/jenkins.list   # stale entry from an earlier run
apt-get update
apt-get install -y ca-certificates curl git python3 python3-pip fontconfig openjdk-21-jre-headless

# --- Docker
command -v docker || curl -fsSL https://get.docker.com | sh
systemctl enable --now docker

# --- Jenkins LTS (setup wizard disabled; configured below)
# Jenkins rotated its repo signing key; take the current one from the Ubuntu keyserver
rm -f /usr/share/keyrings/jenkins-keyring.asc
export GNUPGHOME=$(mktemp -d)
gpg --batch --keyserver hkps://keyserver.ubuntu.com --recv-keys 7198F4B714ABFC68 \
  || curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key | gpg --batch --import
gpg --batch --export 7198F4B714ABFC68 > /usr/share/keyrings/jenkins-keyring.gpg
test -s /usr/share/keyrings/jenkins-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.gpg] https://pkg.jenkins.io/debian-stable binary/" > /etc/apt/sources.list.d/jenkins.list
apt-get update && apt-get install -y jenkins
systemctl stop jenkins || true
usermod -aG docker jenkins
mkdir -p /etc/systemd/system/jenkins.service.d
cat > /etc/systemd/system/jenkins.service.d/override.conf <<'EOF'
[Service]
Environment="JAVA_OPTS=-Djava.awt.headless=true -Djenkins.install.runSetupWizard=false"
EOF
systemctl daemon-reload

# --- Kaggle CLI for the jenkins user
sudo -u jenkins -H python3 -m pip install --user --break-system-packages kaggle

JH=/var/lib/jenkins
# --- plugins
JAR_URL=$(curl -s https://api.github.com/repos/jenkinsci/plugin-installation-manager-tool/releases/latest \
  | grep -o 'https://[^"]*jenkins-plugin-manager-[0-9.]*\.jar' | head -n 1)
curl -fsSL -o /opt/jenkins-plugin-manager.jar "$JAR_URL"
java -jar /opt/jenkins-plugin-manager.jar --war /usr/share/java/jenkins.war --plugin-download-directory $JH/plugins \
  --plugins git github credentials credentials-binding plain-credentials workflow-aggregator timestamper ws-cleanup

# --- public IP for the Jenkins URL
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
IP=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4)

# --- security: admin user, "Logged-in users can do anything" + anonymous read
ADMIN_PW=$(openssl rand -base64 12 | tr -d '/+=' | cut -c1-14)
echo "$ADMIN_PW" > /root/jenkins-admin-password.txt
mkdir -p $JH/init.groovy.d
cat > $JH/init.groovy.d/10-security.groovy <<EOF
import jenkins.model.*
import hudson.security.*
def j = Jenkins.get()
def realm = new HudsonPrivateSecurityRealm(false)
if (realm.getAllUsers().isEmpty()) { realm.createAccount("admin", "${ADMIN_PW}") }
j.setSecurityRealm(realm)
def auth = new FullControlOnceLoggedInAuthorizationStrategy()
auth.setAllowAnonymousRead(true)
j.setAuthorizationStrategy(auth)
JenkinsLocationConfiguration.get().setUrl("http://${IP}:8080/")
j.setNumExecutors(1)
j.save()
EOF

job_xml() {  # $1 = description, $2 = trigger xml, $3 = shell command
cat <<EOF
<?xml version='1.1' encoding='UTF-8'?>
<project>
  <description>$1</description>
  <keepDependencies>false</keepDependencies>
  <properties>
    <com.coravy.hudson.plugins.github.GithubProjectProperty plugin="github">
      <projectUrl>${REPO}/</projectUrl>
      <displayName></displayName>
    </com.coravy.hudson.plugins.github.GithubProjectProperty>
  </properties>
  <scm class="hudson.plugins.git.GitSCM" plugin="git">
    <configVersion>2</configVersion>
    <userRemoteConfigs><hudson.plugins.git.UserRemoteConfig><url>${REPO}.git</url></hudson.plugins.git.UserRemoteConfig></userRemoteConfigs>
    <branches><hudson.plugins.git.BranchSpec><name>*/main</name></hudson.plugins.git.BranchSpec></branches>
    <doGenerateSubmoduleConfigurations>false</doGenerateSubmoduleConfigurations>
    <submoduleCfg class="empty-list"/>
    <extensions/>
  </scm>
  <canRoam>true</canRoam>
  <disabled>false</disabled>
  <blockBuildWhenDownstreamBuilding>false</blockBuildWhenDownstreamBuilding>
  <blockBuildWhenUpstreamBuilding>false</blockBuildWhenUpstreamBuilding>
  <triggers>$2</triggers>
  <concurrentBuild>false</concurrentBuild>
  <builders>
    <hudson.tasks.Shell><command>$3</command></hudson.tasks.Shell>
  </builders>
  <publishers/>
  <buildWrappers>
    <org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper plugin="credentials-binding">
      <bindings>
        <org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
          <credentialsId>kaggle-api</credentialsId>
          <usernameVariable>KAGGLE_USERNAME</usernameVariable>
          <passwordVariable>KAGGLE_KEY</passwordVariable>
        </org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
        <org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
          <credentialsId>dockerhub</credentialsId>
          <usernameVariable>DOCKERHUB_USER</usernameVariable>
          <passwordVariable>DOCKERHUB_TOKEN</passwordVariable>
        </org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
      </bindings>
    </org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper>
    <hudson.plugins.timestamper.TimestamperBuildWrapper plugin="timestamper"/>
  </buildWrappers>
</project>
EOF
}
mkdir -p $JH/jobs/pdc-a2-pipeline $JH/jobs/pdc-a2-bootstrap
job_xml "Part II: GitHub push of data/batch_XX.csv -> Kaggle retrain (T4 x2) -> gate -> Docker deploy" \
  '<com.cloudbees.jenkins.GitHubPushTrigger plugin="github"><spec></spec></com.cloudbees.jenkins.GitHubPushTrigger>' \
  'bash jenkins/build.sh' > $JH/jobs/pdc-a2-pipeline/config.xml
job_xml "Part I (run once by hand): first full training on Kaggle T4 x2 -> first Docker image build-0 -> run app" \
  '' 'MODE=bootstrap bash jenkins/build.sh' > $JH/jobs/pdc-a2-bootstrap/config.xml

chown -R jenkins:jenkins $JH
systemctl enable --now jenkins
echo "PDC-SETUP-DONE  Jenkins: http://${IP}:8080/  user: admin  password: ${ADMIN_PW}"
