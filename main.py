"""
MindPulse - Youth Mental Wellness & Neuro-Emotional Companion
Entry point and application launcher.
"""

import sys
import os
import webbrowser
import threading
import time

# Ensure current directory is on sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.database import init_db
from backend.server import run_server

def main():
    print("=" * 60)
    print("   MINDPULSE: YOUTH MENTAL HEALTH & CBT COMPANION")
    print("   Sophisticated, Privacy-First Mental Wellness System")
    print("=" * 60)
    print("[1/3] Initializing local encrypted database...")
    init_db()
    print("[2/3] Starting high-performance REST API & Application Server...")
    
    port = 8080
    host = "127.0.0.1"
    
    # Launch browser after a brief delay
    def open_browser():
        time.sleep(1.0)
        url = f"http://{host}:{port}"
        print(f"[3/3] Opening user interface at: {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"Note: Could not open browser automatically: {e}")
            print(f"Please open your browser and navigate to: {url}")

    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    print("-" * 60)
    print(f"Server is LIVE on http://{host}:{port}")
    print("Press Ctrl+C to stop the application gracefully.")
    print("-" * 60)
    
    try:
        run_server(host=host, port=port)
    except KeyboardInterrupt:
        print("\nShutting down MindPulse cleanly. Stay safe and well!")
        sys.exit(0)

if __name__ == "__main__":
    main()
