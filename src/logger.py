import logging
import os
from datetime import datetime

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# Vercel only allows writing to /tmp; locally keep using the project folder
base_dir = "/tmp" if os.environ.get("VERCEL") else os.getcwd()
logs_path = os.path.join(base_dir, "logs")
os.makedirs(logs_path, exist_ok=True)

LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

logging.basicConfig(
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(LOG_FILE_PATH),
        logging.StreamHandler(),   # also print to console -> shows in Vercel Logs
    ],
)