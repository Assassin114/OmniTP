"""Lifecycle helpers for the subprocess-based mock server tests."""

import os
import subprocess


def stop_mock_server(proc, *, read_output=False):
    if proc is None:
        return ""
    try:
        if proc.poll() is None:
            # On Windows the batch wrapper's child holds the test log open.
            # Stop only the tree started by this harness before removing its files.
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if read_output and proc.stdout and not proc.stdout.closed:
            return proc.stdout.read()
        return ""
    finally:
        if proc.stdout:
            proc.stdout.close()
