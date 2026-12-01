from fastapi import APIRouter, Request, HTTPException
from fastapi.params import Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.schemas import ChatRequest
from app.agent.service import chat_stream
from app.chat_thread.crud import ChatThreadService
from app.core.database import get_db
from app.security.jwt import get_current_user, UserContext
from app.core.logging import get_logger

logger = get_logger(__name__)


router = APIRouter(prefix="/chat")

def get_agent(request: Request) -> CompiledStateGraph:
    return request.app.state.agent
def get_thread_service(db: AsyncSession = Depends(get_db)) -> ChatThreadService:
    return ChatThreadService(db)

@router.post("", response_class=EventSourceResponse)
async def chat(
    body: ChatRequest,
    agent: CompiledStateGraph=Depends(get_agent),
    chat_thread_service: ChatThreadService = Depends(get_thread_service),
    user_info: UserContext = Depends(get_current_user)
):
    # 1.参数校验
    message = body.message
    decision = body.decision

    if message is None and decision is None:
        raise HTTPException(status_code=400, detail="Missing message or decision")

    if body.thread_id is None:
        raise HTTPException(status_code=400, detail="Missing thread_id")
    # 更新会话的update_at时间
    await chat_thread_service.touch(body.thread_id)
    # 2.调用stream，封装响应结果
    async for chunk in chat_stream(agent, body.thread_id, message or '', decision, user_info):
        yield ServerSentEvent(event=chunk['event'], data=chunk['data'])

