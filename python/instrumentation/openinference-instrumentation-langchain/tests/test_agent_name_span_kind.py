"""A name containing "agent" only turns CHAIN runs into AGENT, never TOOL/RETRIEVER/LLM.

See https://github.com/Arize-ai/openinference/issues/4547.
"""

from typing import Any, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.semconv.trace import SpanAttributes

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND


class _Retriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return [Document(page_content="doc")]


def _kinds(exporter: InMemorySpanExporter) -> Any:
    return {s.name: (s.attributes or {})[KIND] for s in exporter.get_finished_spans()}


def test_tool_with_agent_in_name_is_tool(in_memory_span_exporter: InMemorySpanExporter) -> None:
    @tool
    def transfer_to_billing_agent(reason: str) -> str:
        """Hand the conversation to the billing agent."""
        return reason

    transfer_to_billing_agent.invoke({"reason": "refund"})
    assert _kinds(in_memory_span_exporter) == {"transfer_to_billing_agent": "TOOL"}


def test_retriever_with_agent_in_name_is_retriever(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    _Retriever(name="agent_memory").invoke("q")
    assert _kinds(in_memory_span_exporter) == {"agent_memory": "RETRIEVER"}


def test_chat_model_with_agent_in_name_is_llm(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    FakeListChatModel(responses=["hi"], name="agent_llm").invoke("q")
    assert _kinds(in_memory_span_exporter) == {"agent_llm": "LLM"}


def test_chain_with_agent_in_name_is_still_agent(
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    RunnableLambda(lambda x: x, name="support_agent").invoke("q")
    assert _kinds(in_memory_span_exporter) == {"support_agent": "AGENT"}
