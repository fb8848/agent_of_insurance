from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired

from pydantic import BaseModel, Field
from langgraph.graph import MessagesState

# 意图识别常量
Intent = Literal[
    "chitchat",             # 闲聊
    "recommendation_plan",  # 保险推荐和咨询
    "claim",                # 理赔
    "human_handoff",        # 人工
    "fallback",             # 未知
]

# 路由结果，通常路由结果必须说明判断原因和置信度
class RouteResult(BaseModel):
    intent: Intent = Field(description="The best target intent for the current user turn.")
    confidence: float = Field(ge=0, le=1, description="Routing confidence from 0 to 1.")
    reason: str = Field(description="判断用户意图的理由.")


def _keep_latest(old: Any, new: Any) -> Any:
    return new


def _add_candidate_products(old: list[dict], new: list[dict]) -> list[dict]:
    if not old:
        return new
    merged = {p["id"]: p for p in old + new}
    return list(merged.values())


# 主图的State结构
class ParentState(MessagesState):
    route_info: NotRequired[RouteResult]  # 路由信息
    previous_workflow: NotRequired[str]  # 上一个工作流
    active_workflow: NotRequired[str]  # 当前激活的工作流
    additional_info: NotRequired[Annotated[dict[str, Any], _keep_latest]]  # 拓展信息，用于RAG引用溯源
    insured_profile: NotRequired[dict[str, Any]]  # 用户画像
    candidate_products: NotRequired[Annotated[list[dict[str, Any]], _add_candidate_products]]  # 候选产品

# 上下文信息
@dataclass
class ChatRuntimeContext:
    user_id: str | None
    token: str | None