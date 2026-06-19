#!/bin/bash

cd "C:\Users\natha\Desktop\omscs\7642RLDMSummer2025nbitzko3\project_3" || exit

# Set Git user info if not globally set
git config user.name "nbitzko3"
git config user.email "nbitzko3@gatech.edu"

# Only proceed if there are file changes
if ! git diff --quiet || ! git diff --cached --quiet; then
    git checkout main  # Or whichever branch you want
    git pull origin main

    git add .
    git commit -m "Auto commit at $(date)"
    git push origin main
fi

# -c "/c/Users/natha/Desktop/omscs/7642RLDMSummer2025nbitzko3/project_3/auto_push.sh"
