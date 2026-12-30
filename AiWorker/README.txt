AiWorker - Ubuntu/Linux worker setup
===================================

AiWorker is the existing AiEngine launcher (GuiStart.py + StartupCode/) plus the
worker config in AiWorker/share.AiEngine. It runs llama-server with the affect
engine and opens an outbound SSH reverse tunnel to the AiMainServer.

1. Install dependencies
   chmod +x AiWorker/setup_worker_ubuntu.sh
   ./AiWorker/setup_worker_ubuntu.sh

2. Configure AiWorker/share.AiEngine
   Recommended secure settings:

     [share]
     enabled = false
     api_key = <long-random-shared-secret>
     server_port = 8080

     [forward]
     enabled = true
     ssh_target = aiengine@your-main-server.example.com
     ssh_port = 22
     identity_file = /home/aiengine/.ssh/id_ed25519
     remote_host = 127.0.0.1
     remote_port = 9001

   Every worker needs a unique remote_port (9001, 9002, ...).
   The main server worker entry must use the same api_key and url
   http://127.0.0.1:<remote_port>.

3. SSH key for the tunnel (outbound only, no inbound ports on the worker)
   sudo -u aiengine ssh-keygen -t ed25519
   # add ~/.ssh/id_ed25519.pub to the main server's aiengine user authorized_keys

4. Test run
   .venv/bin/python GuiStart.py --no-browser

5. Install as systemd service
   sudo useradd --system --create-home --shell /usr/sbin/nologin aiengine
   sudo mkdir -p /opt/AiEngine
   sudo cp -a . /opt/AiEngine/
   sudo chown -R aiengine:aiengine /opt/AiEngine
   sudo cp AiWorker/aiengine-worker.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now aiengine-worker
   sudo journalctl -u aiengine-worker -f

GPU build:
  Install the NVIDIA driver + CUDA Toolkit (nvcc on PATH, e.g.
  /usr/local/cuda/bin/nvcc) and run:
    .venv/bin/python GuiStart.py --no-browser --rebuild

GPU is preferred. If a CUDA build fails, the launcher prints a loud warning and
falls back to CPU-only; pass --rebuild to retry after fixing CUDA.
