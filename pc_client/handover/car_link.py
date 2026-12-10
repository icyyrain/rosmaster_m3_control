"""Reaching the car from the PC: open ports, ping, SSH and sudo.

Light on purpose (no camera or arm imports), so car_power starts at once.
"""

import getpass
import logging
import socket
import subprocess
import sys
import time
from pathlib import Path

# paramiko logs a traceback for every refused handshake (a car still booting);
# the callers here report what matters themselves.
logging.getLogger('paramiko').addHandler(logging.NullHandler())


def port_open(host, port, timeout=1.5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pinged(host, run=subprocess.run):
    """One ping; True only for a real reply (Windows reports some failures as success)."""
    if sys.platform.startswith('win'):
        command = ['ping', '-n', '1', '-w', '1000', host]
    else:
        command = ['ping', '-c', '1', '-W', '1', host]
    try:
        result = run(command, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and b'ttl=' in result.stdout.lower()


def wait_for(ready, timeout, what, clock=time.monotonic, sleep=time.sleep, every_s=10.0,
             out=print):
    """Poll `ready` until true or `timeout` s pass, saying every `every_s` s that it waits."""
    start = said = clock()
    while True:
        if ready():
            return True
        now = clock()
        if now - start >= timeout:
            return False
        if now - said >= every_s:
            out('  still waiting for {} ({:.0f} s)...'.format(what, now - start))
            said = now
        sleep(0.5)


def connect_ssh(host, user, ask_password=getpass.getpass, ssh_module=None):
    """SSH to the car: this PC's keys first, then the password, asked here and not kept."""
    paramiko = ssh_module
    if paramiko is None:
        import paramiko

    def client():
        ssh = paramiko.SSHClient()
        known_hosts = Path.home() / '.ssh' / 'known_hosts'
        if known_hosts.is_file():
            ssh.load_host_keys(str(known_hosts))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        return ssh

    ssh = client()
    if ssh.get_host_keys().lookup(host) is None:
        raise RuntimeError('the car\'s host key is not in {}: check it once with '
                           '"ssh {}@{}"'.format(Path.home() / '.ssh' / 'known_hosts', user, host))
    try:
        ssh.connect(host, username=user, timeout=8, auth_timeout=8, banner_timeout=8)
        return ssh
    except paramiko.SSHException:   # no key of ours accepted (or none at all)
        ssh.close()
    password = ask_password('Password for {}@{} (used for this login only): '.format(user, host))
    ssh = client()
    try:
        ssh.connect(host, username=user, password=password, look_for_keys=False,
                    allow_agent=False, timeout=8, auth_timeout=8, banner_timeout=8)
    except Exception:
        ssh.close()
        raise
    return ssh


def connect_when_ready(host, user, ask_password=getpass.getpass, timeout=120.0, connect=None,
                       ssh_module=None, clock=time.monotonic, sleep=time.sleep, every_s=5.0):
    """connect_ssh, tried again while the car's SSH is still starting (reset, no banner)."""
    paramiko = ssh_module
    if paramiko is None:
        import paramiko
    connect = connect or connect_ssh
    deadline = clock() + timeout
    while True:
        try:
            return connect(host, user, ask_password=ask_password)
        except paramiko.AuthenticationException:
            raise
        except (OSError, EOFError, paramiko.SSHException):
            if clock() >= deadline:
                raise
            sleep(every_s)


def run(ssh, command, stdin_text=None, timeout=60.0):
    """Run `command` on the car; (exit status, output with stderr merged in by the caller)."""
    stdin, stdout, _ = ssh.exec_command(command, timeout=timeout)
    if stdin_text:
        stdin.write(stdin_text)
        stdin.flush()
    stdin.channel.shutdown_write()
    output = stdout.read().decode('utf-8', 'replace')
    return stdout.channel.recv_exit_status(), output


def sudo(ssh, command, password, stdin_text='', timeout=60.0):
    """Run `command` as root. The password goes to sudo on stdin, ahead of the command's input."""
    return run(ssh, "sudo -S -p '' {} 2>&1".format(command), password + '\n' + stdin_text,
               timeout)
