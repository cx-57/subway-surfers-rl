"""Use the calibrated compositor and send ordered arrow pairs on its CDP session."""
import asyncio

from pixel_bc.browser import Browser as Transport, Frame, Latest

__all__ = ["Browser", "Frame", "Latest"]

CODES = {"ArrowLeft": 37, "ArrowUp": 38, "ArrowRight": 39, "ArrowDown": 40}


class Browser(Transport):
    async def tap(self, key):
        """Queue down then up without waiting a browser round trip between them."""
        code = CODES[key]
        args = dict(key=key, code=key, windowsVirtualKeyCode=code)
        send = self.cdp.send
        try:
            # A single session sends in order. Wait for both acknowledgements,
            # even if the first command fails. Never retry a failed keydown.
            replies = await asyncio.wait_for(asyncio.gather(
                send("Input.dispatchKeyEvent", dict(args, type="rawKeyDown")),
                send("Input.dispatchKeyEvent", dict(args, type="keyUp")),
                return_exceptions=True), self.input_timeout)
            for result in replies:
                if isinstance(result, BaseException):
                    raise result
        except BaseException:
            try:
                await asyncio.wait_for(send("Input.dispatchKeyEvent", dict(args, type="keyUp")),
                                       self.input_timeout)
            except Exception:
                pass
            raise


def effect_time(key, source, issued, returned, events, before):
    """Use a unique trusted keydown for causality only after a timely full tap."""
    if returned-source <= .25 and len(events) == before+1:
        stamp, observed = events[before]
        if observed == key and issued <= stamp <= returned:
            return stamp
    # A delayed acknowledgement must still invalidate training. Ambiguous
    # events get no timing shortcut and fail the usual end-of-round checks.
    return returned
