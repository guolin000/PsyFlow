import asyncio
import unittest
from threading import Event
from unittest.mock import patch

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.agents.harness import AgentToolPlan
from app.api.routes import router
from app.core.config import Settings
from app.core.security import current_user
from app.models.entities import UserAccount
from app.schemas.dtos import AiMessage
from app.services.chat import ChatService


class ChatStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_responds_while_chat_prepares_turn(self):
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[current_user] = lambda: UserAccount(roles_csv="ROLE_USER")
        loop = asyncio.get_running_loop()
        preparing = asyncio.Event()
        release = Event()

        def prepare_turn(service, user, request):
            loop.call_soon_threadsafe(preparing.set)
            if not release.wait(timeout=5):
                raise AssertionError("Chat preparation blocked the health request")
            return 1, "session-id", [AiMessage(role="user", content=request.message)], AgentToolPlan(None, None)

        with (
            patch("app.api.routes.get_settings", return_value=Settings(ai_provider="mock")),
            patch.object(ChatService, "_prepare_turn", prepare_turn),
            patch.object(ChatService, "_save_assistant_message") as save_assistant,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                chat = asyncio.create_task(client.post("/api/chat/stream", json={"message": "你好"}))
                try:
                    await asyncio.wait_for(preparing.wait(), timeout=5)
                    health = await asyncio.wait_for(client.get("/actuator/health"), timeout=5)
                    self.assertEqual(health.json(), {"status": "UP"})
                    self.assertFalse(chat.done())
                finally:
                    release.set()
                    response = await chat

        self.assertEqual(response.status_code, 200)
        events = [line for line in response.text.splitlines() if line.startswith("event: ")]
        self.assertEqual(events[0], "event: meta")
        self.assertEqual(events[-1], "event: done")
        self.assertIn("event: token", events[1:-1])
        save_assistant.assert_called_once()
