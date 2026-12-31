AiMainServer - public site + queue for AiWorker machines
=======================================================

AiMainServer is a small Flask app:
  - login (hashed passwords in users.json, signed session cookie)
  - HTML/JS chat window
  - in-memory queue + scheduler
  - sticky cache: session_id -> worker name (so affect state stays on one worker)
  - reverse proxy to worker /v1/chat/completions with each worker's API key

It never exposes worker URLs or keys to users.

1. Install
   chmod +x AiMainServer/setup_main_ubuntu.sh
   ./AiMainServer/setup_main_ubuntu.sh

2. Configure AiMainServer/config.json

   {
     "host": "127.0.0.1",
     "port": 8000,
     "sticky_minutes": 30,
     "queue_timeout_seconds": 300,
     "workers": [
       {"name": "worker-1", "url": "http://127.0.0.1:9001", "api_key": "same-as-worker", "enabled": true},
       {"name": "worker-2", "url": "http://127.0.0.1:9002", "api_key": "same-as-worker-2", "enabled": true}
     ]
   }

   With SSH reverse tunnels: worker-1 forwards remote_port 9001 on the main
   server to its local 8080, worker-2 uses 9002, etc. The main server only
   talks to 127.0.0.1:<remote_port>.

3. Create a user (hashed password)
   .venv/bin/python -m AiMainServer.manage adduser admin
   # or: .venv/bin/python -m AiMainServer.manage listusers

4. Test
   .venv/bin/python -m AiMainServer.app
   # open http://127.0.0.1:8000/ (bind host is 127.0.0.1 by default)

5. Production
   - Run behind Caddy/Nginx with HTTPS and proxy to 127.0.0.1:8000.
   - Set AIENGINE_SECRET_KEY (or let it generate AiMainServer/.secret_key).
   - Set AIENGINE_COOKIE_SECURE=1 when HTTPS is active.
   - Install AiMainServer/ai-main-server.service with systemd (single
     gunicorn worker + multiple threads, because the scheduler/cache is
     in-memory).

Token accounting:
  - Every completed chat response records usage from the worker (`usage` block;
    streaming requests force `stream_options.include_usage` and parse the final
    usage chunk).
  - Per-user totals are stored atomically in AiMainServer/usage.json (mode 0600,
    ignored by git); GET /api/usage returns the logged-in user's usage.
  - Optional quotas in config.json: `token_quota_total` and
    `token_quota_daily` (0 = unlimited). Calls over quota get HTTP 429.

Notes:
  - The sticky cache lives in the main server's memory. If the main server
    restarts, it is lost; users are simply reassigned to the next free worker.
  - Workers keep their own llama-server affect state; no user data is stored
    on the main server except login users and the in-memory session cache.
  - To add workers later, add entries to config.json and restart the main
    server (or extend the scheduler with Redis later).
