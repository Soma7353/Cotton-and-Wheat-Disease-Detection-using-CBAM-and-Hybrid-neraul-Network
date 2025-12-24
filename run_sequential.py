import subprocess
import os
from datetime import datetime

log_dir = "training_logs"
os.makedirs(log_dir, exist_ok=True)

commands = [
    ("wheat", "rbnet"),
    ("wheat", "rbnet_cbam"),
    ("wheat", "rbnet_cbam_hybrid"),
    ("cotton", "rbnet"),
    ("cotton", "rbnet_cbam"),
    ("cotton", "rbnet_cbam_hybrid")
]

for crop, model in commands:
    cmd = f"python -m training.train --crop {crop} --model {model}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{crop}_{model}_{timestamp}.log")
    
    print(f"\n=== Starting: {cmd} ===\nLogging to: {log_file}\n")
    
    # Run the training command
    with open(log_file, "w") as f:
        process = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
        process.communicate()
    
    # Ignore exit code 1 (common for Windows PyTorch), just log it
    if process.returncode != 0:
        print(f"⚠ Note: Command {cmd} returned exit code {process.returncode}. Check logs if needed.")
    else:
        print(f"✅ Finished: {cmd}\nLogs saved to: {log_file}\n")
