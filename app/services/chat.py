from __future__ import annotations

import json
import logging

from starlette.concurrency import run_in_threadpool

from app.agents.harness import AgentToolPlan, MindBridgeAgentHarness
from app.core.config import Settings
from app.core.database import session_scope
from app.models.entities import ChatSession, UserAccount
from app.schemas.dtos import AiMessage, ChatRequest, ChatStreamEvent
from app.services.ai import AiClient
from app.services.mcp_client import MindBridgeMcpToolClient
from app.services.tool_queue import ToolQueueService


logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ai = AiClient(settings)

    async def stream_chat(self, user: UserAccount, request: ChatRequest):
        session_id, public_id, messages, tool_plan = await run_in_threadpool(self._prepare_turn, user, request)
        yield sse("meta", ChatStreamEvent(type="meta", sessionId=public_id).model_dump(by_alias=True))
        assistant = []
        async for token in self.ai.stream(messages):
            assistant.append(token)
            yield sse("token", ChatStreamEvent(type="token", sessionId=public_id, content=token).model_dump())
        if assistant:
            await run_in_threadpool(self._save_assistant_message, user, session_id, "".join(assistant))
        report_id = tool_plan.report_id
        try:
            if report_id is not None:
                if self.settings.tool_queue_enabled:
                    await run_in_threadpool(self._enqueue_tools, report_id, tool_plan.risk_level)
                else:
                    await MindBridgeMcpToolClient(self.settings).handle_report(report_id, tool_plan.risk_level)
        except Exception as exc:
            logger.warning(
                "Post-response tool dispatch failed for session=%s report_id=%s: %s",
                public_id,
                report_id,
                exc,
                exc_info=True,
            )
        yield sse("done", ChatStreamEvent(type="done", sessionId=public_id).model_dump())

    def _prepare_turn(
        self, user: UserAccount, request: ChatRequest,
    ) -> tuple[int, str, list[AiMessage], AgentToolPlan]:
        with session_scope() as db:
            outcome = MindBridgeAgentHarness(db, self.settings).run(user, request)
            return outcome.session.id, outcome.session.public_id, outcome.response_messages, outcome.tool_plan

    def _save_assistant_message(self, user: UserAccount, session_id: int, content: str) -> None:
        with session_scope() as db:
            session = db.get(ChatSession, session_id)
            if session is None:
                raise ValueError("Session not found")
            MindBridgeAgentHarness(db, self.settings).save_assistant_message(user, session, content)

    def _enqueue_tools(self, report_id: int, risk_level: str | None) -> None:
        with session_scope() as db:
            ToolQueueService(db, self.settings).enqueue_report(report_id, risk_level)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
