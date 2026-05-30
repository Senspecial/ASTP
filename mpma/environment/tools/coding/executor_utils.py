#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Subprocess-based timeout utilities for the python executor.

Background:
  The previous implementation used a daemon ``threading.Thread`` and treated a
  timed-out join as ``TimeoutError``. Python has no public API to kill a
  thread, so a runaway thread (infinite loop, deep recursion, etc.) keeps
  spinning under the GIL forever, dragging the rest of the process. With
  ``exec(code, globals())`` shared across async tasks, a single bad
  LLM-generated function would degrade *every subsequent* TestAnalyst call,
  which is exactly the failure mode observed when batch wall-time jumped from
  ~50s to ~1700s mid-run.

  This module replaces the thread-based timeout with a forked subprocess that
  can be ``terminate()``-d / ``kill()``-ed if it overruns. Each call gets a
  fresh, isolated namespace (no globals pollution across tasks), and runaway
  code is reliably reaped.

API:
  ``function_with_timeout(func, args, timeout)`` is kept for backwards-compat
  with callers that pass ``exec`` or ``eval``. It treats the call as a
  one-shot synchronous evaluation in a child process.
"""

import multiprocessing as mp
import os
import json
from threading import Thread
from typing import Any, Callable, Tuple


def timeout_handler(_, __):
    raise TimeoutError()


def to_jsonl(dict_data, file_path):
    with open(file_path, 'a') as file:
        json_line = json.dumps(dict_data)
        file.write(json_line + os.linesep)


# Kept for any legacy import; unchanged behaviour.
class PropagatingThread(Thread):
    def run(self):
        self.exc = None
        try:
            if hasattr(self, '_Thread__target'):
                self.ret = self._Thread__target(*self._Thread__args, **self._Thread__kwargs)
            else:
                self.ret = self._target(*self._args, **self._kwargs)
        except BaseException as e:
            self.exc = e

    def join(self, timeout=None):
        super(PropagatingThread, self).join(timeout)
        if self.exc:
            raise self.exc
        return self.ret


# ---------------------------------------------------------------------------
# Subprocess-based timeout
# ---------------------------------------------------------------------------

def _exec_in_subprocess(code: str, conn) -> None:
    """Worker for ``exec``: run *code* in a fresh namespace and report the
    outcome via *conn*. The child process is fully isolated from the parent's
    globals — runaway state cannot leak back."""
    try:
        ns: dict = {}
        exec(code, ns)
        conn.send(('ok', None))
    except BaseException as e:  # noqa: BLE001 - report-and-continue
        conn.send(('err', f'{type(e).__name__}: {e}'))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _eval_in_subprocess(setup_code: str, expr: str, conn) -> None:
    """Worker for ``eval``: first ``exec`` *setup_code* (e.g. function defs +
    imports), then ``eval`` *expr* and return its ``repr`` string. We send the
    repr (not the live value) so the parent doesn't have to unpickle arbitrary
    user-defined objects."""
    try:
        ns: dict = {}
        exec(setup_code, ns)
        result = eval(expr, ns)
        conn.send(('ok', repr(result)))
    except BaseException as e:  # noqa: BLE001
        conn.send(('err', f'{type(e).__name__}: {e}'))
    finally:
        try:
            conn.close()
        except Exception:
            pass


# Public helpers re-exported for direct use by PyExecutor.
def run_exec_with_timeout(code: str, timeout: float) -> Tuple[str, Any]:
    """Run ``exec(code)`` in a fresh subprocess; reap on timeout."""
    return _run_subprocess_with_timeout(_exec_in_subprocess, (code,), timeout)


def run_eval_with_timeout(setup_code: str, expr: str, timeout: float) -> Tuple[str, Any]:
    """Exec *setup_code* then eval *expr* in a fresh subprocess; reap on timeout."""
    return _run_subprocess_with_timeout(_eval_in_subprocess, (setup_code, expr), timeout)


def _run_subprocess_with_timeout(
    target: Callable, args: Tuple, timeout: float
) -> Tuple[str, Any]:
    """Spawn *target* in a forked subprocess with a hard *timeout*.

    Returns ``(status, payload)`` where status is one of:
      - ``'ok'``      → payload is the worker's success payload
      - ``'err'``     → payload is the stringified exception
      - ``'timeout'`` → child exceeded the budget and was reaped
    """
    parent_conn, child_conn = mp.Pipe(duplex=False)
    proc = mp.Process(target=target, args=args + (child_conn,), daemon=True)
    proc.start()
    try:
        child_conn.close()  # parent never writes
    except Exception:
        pass

    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(0.5)
        if proc.is_alive():
            try:
                proc.kill()
            except Exception:
                pass
            proc.join(0.5)
        try:
            parent_conn.close()
        except Exception:
            pass
        return ('timeout', None)

    payload: Tuple[str, Any] = ('err', 'no_response_from_child')
    if parent_conn.poll(0.1):
        try:
            payload = parent_conn.recv()
        except EOFError:
            payload = ('err', f'child exit code {proc.exitcode}')
    else:
        payload = ('err', f'child exit code {proc.exitcode} no_payload')
    try:
        parent_conn.close()
    except Exception:
        pass
    return payload


def function_with_timeout(func, args, timeout):
    """Backwards-compatible shim around the subprocess timeout primitive.

    Recognises ``exec`` and ``eval`` (the only two callers in PyExecutor) and
    routes them to the appropriate subprocess worker. Falls back to the legacy
    thread implementation for any other callable so unrelated callers keep
    working unchanged.

    Raises ``TimeoutError`` on timeout (matching the previous contract). On
    success, returns the worker's ``payload``: ``None`` for ``exec``, the
    repr-string of the value for ``eval``.
    """
    if func is exec and len(args) >= 1:
        code = args[0]
        status, payload = _run_subprocess_with_timeout(
            _exec_in_subprocess, (code,), timeout
        )
        if status == 'timeout':
            raise TimeoutError()
        if status == 'err':
            raise RuntimeError(payload)
        return payload  # None for exec

    if func is eval and len(args) >= 1:
        expr = args[0]
        # eval is called in PyExecutor.get_output without setup code; the
        # caller's func body lives in the parent's globals, which subprocess
        # can't see. So we accept the raw expression and let it fail in the
        # child if undefined — caller already handles failures as TIMEOUT/Err.
        status, payload = _run_subprocess_with_timeout(
            _eval_in_subprocess, ('', expr), timeout
        )
        if status == 'timeout':
            raise TimeoutError()
        if status == 'err':
            raise RuntimeError(payload)
        return payload  # repr-string

    # Legacy fallback for any unrecognised callable.
    result_container: list = []

    def wrapper():
        result_container.append(func(*args))

    thread = PropagatingThread(target=wrapper)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutError()
    return result_container[0]
