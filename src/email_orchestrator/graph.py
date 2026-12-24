"""
Wire the nodes into a LangGraph StateGraph that mirrors the flow diagram.

    START -> preprocess -> dedup_and_context --dup--> END
                                     |
                                     v
                     classify_intent -> score_confidence
                                     |
              +-------- low ---------+--------- high --------+
              v                                              v
     create_human_ticket                                select_tool
              v                                              v
     human_support_queue                             load_tool_metadata
              |                                              v
              |                                        validate_tool
              |                             +---- invalid ---+--- valid ----+
              |                             v                               v
              |                      reject_escalate                  execute_tool
              |                             |                               v
              |                             |                      capture_api_result
              |                             |                               v
              |                             |                     response_generation
              |                             |                               v
              |                             |   +----- edit ------> generate_email_draft
              |                             |   |                           v
              |                             |   +------------------- human_review  (interrupt)
              |                             |          reject /           | approve
              v                             v         v                   v
                   end_human_handling  <--------------               send_email
                          v                                               v
                         END                                             END
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as n
from .state import EmailState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(EmailState)

    for name, fn in [
        ("preprocess", n.preprocess),
        ("dedup_and_context", n.dedup_and_context),
        ("classify_intent", n.classify_intent),
        ("score_confidence", n.score_confidence),
        ("create_human_ticket", n.create_human_ticket),
        ("human_support_queue", n.human_support_queue),
        ("select_tool", n.select_tool),
        ("load_tool_metadata", n.load_tool_metadata),
        ("validate_tool", n.validate_tool),
        ("reject_escalate", n.reject_escalate),
        ("execute_tool", n.execute_tool),
        ("capture_api_result", n.capture_api_result),
        ("response_generation", n.response_generation),
        ("generate_email_draft", n.generate_email_draft),
        ("human_review", n.human_review),
        ("send_email", n.send_email),
        ("end_human_handling", n.end_human_handling),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "preprocess")
    g.add_edge("preprocess", "dedup_and_context")
    g.add_conditional_edges("dedup_and_context", n.route_after_dedup,
                            {"duplicate": END, "new": "classify_intent"})
    g.add_edge("classify_intent", "score_confidence")
    g.add_conditional_edges("score_confidence", n.route_on_confidence,
                            {"low": "create_human_ticket", "high": "select_tool"})

    # low-confidence branch
    g.add_edge("create_human_ticket", "human_support_queue")
    g.add_edge("human_support_queue", "end_human_handling")

    # high-confidence branch
    g.add_edge("select_tool", "load_tool_metadata")
    g.add_edge("load_tool_metadata", "validate_tool")
    g.add_conditional_edges("validate_tool", n.route_on_validation,
                            {"invalid": "reject_escalate", "valid": "execute_tool"})
    g.add_edge("reject_escalate", "end_human_handling")
    g.add_edge("execute_tool", "capture_api_result")
    g.add_edge("capture_api_result", "response_generation")
    g.add_edge("response_generation", "generate_email_draft")
    g.add_edge("generate_email_draft", "human_review")
    g.add_conditional_edges("human_review", n.route_on_review,
                            {"approve": "send_email", "edit": "generate_email_draft",
                             "reject": "end_human_handling"})
    g.add_edge("send_email", END)
    g.add_edge("end_human_handling", END)

    # A checkpointer is REQUIRED for interrupt(): it saves the paused state so a
    # human can resume it later (even from another process if you use SQLite/Postgres).
    return g.compile(checkpointer=checkpointer or InMemorySaver())
