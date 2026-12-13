"""Cooperative cancellation; never swallow it in a verifier's exception handler."""
from contextvars import ContextVar
from threading import Event
from urllib.parse import urlsplit

class AnalysisCancelled(BaseException):
    pass

current_cancel: ContextVar[Event | None] = ContextVar('current_cancel', default=None)

def checkpoint():
    event = current_cancel.get()
    if event is not None and event.is_set():
        raise AnalysisCancelled()

class CancellableReviewer:
    def __init__(self, client): self.client = client
    def __getattr__(self, name): return getattr(self.client, name)
    def ask(self, *args, **kwargs):
        checkpoint()
        result = self.client.ask(*args, **kwargs)
        checkpoint()
        return result

def wrap(bundle):
    return (CancellableReviewer(bundle[0]), bundle[1]) if bundle and current_cancel.get() is not None else bundle


def cancellable_post(url, *, json, timeout, headers=None):
    """Cancel the HTTP client wait promptly in streamed analyses. Remote servers
    may continue computation after disconnect; do not claim remote termination.
    """
    import requests
    event=current_cancel.get()
    loopback=urlsplit(url).hostname in {'localhost','127.0.0.1','::1'}
    if event is None and loopback:
        with requests.Session() as session:
            session.trust_env=False
            return session.post(url,json=json,timeout=timeout,headers=headers)
    if event is None:
        return requests.post(url,json=json,timeout=timeout,headers=headers)
    import asyncio, httpx
    async def perform():
        connect,read=timeout if isinstance(timeout,tuple) else (min(6,timeout),timeout)
        async with httpx.AsyncClient(trust_env=not loopback,timeout=httpx.Timeout(read,connect=connect)) as client:
            task=asyncio.create_task(client.post(url,json=json,headers=headers))
            try:
                while not task.done():
                    checkpoint()
                    await asyncio.wait({task},timeout=.1)
                checkpoint()
                r=await task
                # Preserve requests response interface for existing gateways.
                response=requests.Response();response.status_code=r.status_code
                response.headers.update(r.headers);response._content=r.content;response.url=str(r.url)
                return response
            except httpx.TimeoutException as exc:raise requests.exceptions.ReadTimeout('Reviewer HTTP timeout') from exc
            except httpx.HTTPError as exc:raise requests.RequestException('Reviewer HTTP error') from exc
            finally:
                if not task.done():
                    task.cancel();await asyncio.gather(task,return_exceptions=True)
    return asyncio.run(perform())
