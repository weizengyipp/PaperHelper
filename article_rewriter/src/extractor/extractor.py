import os
import hashlib
from datetime import datetime

def get_data_dir() -> str:
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def generate_filename(url: str) -> str:
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"article_{url_hash}_{timestamp}.txt"