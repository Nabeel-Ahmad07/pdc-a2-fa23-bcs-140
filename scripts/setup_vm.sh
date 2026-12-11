#!/usr/bin/env bash
# One-time setup of the EC2 VM (Ubuntu 24.04, t3.medium or bigger, 30 GB disk).
# Installs Docker, Jenkins (port 8080), the Kaggle CLI, and lets Jenkins use Docker.
# Security group inbound: 22 (your IP), 8080 (Jenkins, 0.0.0.0/0 for the GitHub webhook), 8000 (app).
set -euo pipefail

sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git python3 python3-pip python3-venv fontconfig openjdk-21-jre

# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo systemctl enable --now docker

# Jenkins LTS
sudo curl -fsSL -o /usr/share/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" | \
  sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update && sudo apt-get install -y jenkins
sudo usermod -aG docker jenkins

# Kaggle CLI for the jenkins user
sudo -u jenkins -H python3 -m pip install --user --break-system-packages kaggle

# 2 GB swap: docker build + app + Jenkins on 4 GB RAM is tight
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

sudo systemctl restart jenkins
echo "Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
