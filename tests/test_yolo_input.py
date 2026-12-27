import asyncio
from types import SimpleNamespace
import unittest

from runner.browser import Browser, effect_time


class TestInput(unittest.IsolatedAsyncioTestCase):
    async def test_release_is_sent_while_down_ack_pending(self):
        released = asyncio.Event()
        calls = []
        async def send(method, args):
            self.assertEqual(method, "Input.dispatchKeyEvent")
            calls.append((args["type"], args["code"], args["windowsVirtualKeyCode"]))
            if args["type"] == "rawKeyDown":
                await released.wait()
            else:
                released.set()
        b = SimpleNamespace(cdp=SimpleNamespace(send=send), input_timeout=.5)
        await Browser.tap(b, "ArrowUp")
        self.assertEqual(calls, [("rawKeyDown","ArrowUp",38),("keyUp","ArrowUp",38)])

    async def test_failed_command_cannot_be_treated_as_success(self):
        calls = []
        async def send(method, args):
            calls.append(args["type"])
            if args["type"] == "keyUp" and len(calls)==2:
                raise RuntimeError("failed release")
        b = SimpleNamespace(cdp=SimpleNamespace(send=send), input_timeout=.5)
        with self.assertRaisesRegex(RuntimeError, "failed release"):
            await Browser.tap(b, "ArrowLeft")
        self.assertEqual(calls, ["rawKeyDown","keyUp","keyUp"])

    def test_effect_never_rescues_a_late_or_mismatched_press(self):
        event = (1.13,"ArrowLeft")
        def effect(events, returned=1.2):
            return effect_time("ArrowLeft",1.,1.1,returned,events,0)
        self.assertEqual(effect([event]),1.13)
        self.assertEqual(effect([event],1.26),1.26)
        for events in ([],[event,event],[(1.12,"ArrowRight")],[(1.05,"ArrowLeft")]):
            self.assertEqual(effect(events),1.2)


class TestMenu(unittest.IsolatedAsyncioTestCase):
    async def test_recheck_after_geometry_wait(self):
        from unittest.mock import AsyncMock
        box = dict(x=0,y=0,width=1428,height=822)
        click = AsyncMock()
        canvas = SimpleNamespace(bounding_box=AsyncMock(return_value=box))
        browser = SimpleNamespace(canvas=canvas, clip=box, input_timeout=1.,
                                  page=SimpleNamespace(mouse=SimpleNamespace(click=click)))
        pt = dict(x=.5, y=.5)
        self.assertFalse(await Browser.click(browser, pt, lambda:False))
        click.assert_not_awaited()
        await Browser.click(browser, pt, lambda:True)
        click.assert_awaited_once_with(714.,411.)
        canvas.bounding_box.return_value = dict(box, width=1024)
        with self.assertRaisesRegex(RuntimeError, "Canvas moved"):
            await Browser.click(browser, pt, lambda:True)
        self.assertEqual(click.await_count, 1)
