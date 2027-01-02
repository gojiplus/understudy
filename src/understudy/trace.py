"""Trace: the source of truth for what happened during a rehearsal."""

# Pydantic resolves these annotations at runtime.
from datetime import datetime, timedelta  # noqa: TC003
from typing import Any

from pydantic import BaseModel, Field


class TurnMetrics(BaseModel):
    """Efficiency metrics for a single turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_ms: int = 0


class TraceMetrics(BaseModel):
    """Aggregated efficiency metrics across all turns."""

    turns: list[TurnMetrics] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        """Sum of input tokens across all turns."""
        return sum(t.input_tokens for t in self.turns)

    @property
    def total_output_tokens(self) -> int:
        """Sum of output tokens across all turns."""
        return sum(t.output_tokens for t in self.turns)

    @property
    def total_thinking_tokens(self) -> int:
        """Sum of thinking tokens across all turns."""
        return sum(t.thinking_tokens for t in self.turns)

    @property
    def total_tokens(self) -> int:
        """Combined input, output, and thinking tokens across all turns."""
        return (
            self.total_input_tokens
            + self.total_output_tokens
            + self.total_thinking_tokens
        )

    @property
    def agent_time_ms(self) -> int:
        """Total agent latency in milliseconds across all turns."""
        return sum(t.latency_ms for t in self.turns)

    @property
    def avg_turn_latency_ms(self) -> float:
        """Mean agent latency per turn in milliseconds (0 if no turns)."""
        return self.agent_time_ms / len(self.turns) if self.turns else 0


class StateSnapshot(BaseModel):
    """Snapshot of agent state after a turn."""

    turn_number: int
    state: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime | None = None


class ToolCall(BaseModel):
    """A single tool invocation recorded from the agent."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    timestamp: datetime | None = None
    error: str | None = None
    agent_name: str | None = None
    call_id: str | None = None
    execution_id: str | None = None
    agent_path: tuple[str, ...] = ()


class AgentTransfer(BaseModel):
    """Records a handoff between agents in multi-agent systems."""

    from_agent: str
    to_agent: str
    timestamp: datetime | None = None


class Turn(BaseModel):
    """One turn in the conversation."""

    role: str  # "user" or "agent"
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    timestamp: datetime | None = None
    agent_name: str | None = None


class AgentExecution(BaseModel):
    """One invocation, distinguished from other invocations of the same agent."""

    id: str
    agent_name: str
    agent_path: tuple[str, ...] = ()
    parent_id: str | None = None
    status: str = "running"
    error: str | None = None


class Trace(BaseModel):
    """The full execution trace of a rehearsal.

    This is the source of truth. Assert against this, not the prose.
    """

    scene_id: str
    turns: list[Turn] = Field(default_factory=list)
    terminal_state: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    agent_transfers: list[AgentTransfer] = Field(default_factory=list)
    executions: list[AgentExecution] = Field(default_factory=list)
    tools_observed: bool = True
    agents_observed: bool = True
    metrics: TraceMetrics = Field(default_factory=TraceMetrics)
    state_snapshots: list[StateSnapshot] = Field(default_factory=list)

    @property
    def tool_calls(self) -> list[ToolCall]:
        """All tool calls across all turns, in order."""
        if not self.tools_observed:
            raise ValueError("This adapter does not observe tool calls")
        calls = []
        for turn in self.turns:
            calls.extend(turn.tool_calls)
        return calls

    @property
    def turn_count(self) -> int:
        """Number of turns recorded in the trace."""
        return len(self.turns)

    @property
    def duration(self) -> timedelta | None:
        """Wall-clock duration, or None if start/finish is missing."""
        if self.started_at and self.finished_at:
            return self.finished_at - self.started_at
        return None

    def called(self, tool_name: str, **kwargs: Any) -> bool:
        """Check if a tool was called, optionally with specific arguments.

        Args:
            tool_name: Name of the tool to look for.
            **kwargs: Argument values the call must have made, compared by
                equality against the recorded call arguments.

        Returns:
            True if a matching call exists in the trace.

        Examples:
            trace.called("lookup_order")
            trace.called("lookup_order", order_id="ORD-10027")
        """
        for call in self.tool_calls:
            if call.tool_name == tool_name:
                if not kwargs:
                    return True
                if all(call.arguments.get(k) == v for k, v in kwargs.items()):
                    return True
        return False

    def calls_to(self, tool_name: str) -> list[ToolCall]:
        """Get all calls to a specific tool."""
        return [c for c in self.tool_calls if c.tool_name == tool_name]

    def call_sequence(self) -> list[str]:
        """Ordered list of tool names called."""
        return [c.tool_name for c in self.tool_calls]

    def conversation_text(self) -> str:
        """Render the conversation as readable text (for judge input)."""
        lines = []
        for turn in self.turns:
            prefix = "[USER]" if turn.role == "user" else "[AGENT]"
            if turn.agent_name:
                prefix = f"[{turn.agent_name.upper()}]"
            lines.append(f"{prefix}: {turn.content}")
            for call in turn.tool_calls:
                lines.append(f"  -> {call.tool_name}({call.arguments})")
                if call.result is not None:
                    result_str = str(call.result)
                    if len(result_str) > 200:
                        result_str = result_str[:200] + "..."
                    lines.append(f"  <- {result_str}")
        return "\n".join(lines)

    def agents_invoked(self) -> list[str]:
        """Get list of unique agent names that participated in the conversation."""
        if not self.agents_observed:
            raise ValueError("This adapter does not observe agent identity")
        agents = {execution.agent_name for execution in self.executions}
        for turn in self.turns:
            if turn.agent_name:
                agents.add(turn.agent_name)
        if self.tools_observed:
            for call in self.tool_calls:
                if call.agent_name:
                    agents.add(call.agent_name)
        return sorted(agents)

    def agent_called(self, agent: str, tool: str) -> bool:
        """Check if a specific agent called a specific tool."""
        if not self.agents_observed:
            raise ValueError("This adapter does not observe agent identity")
        return any(
            call.agent_name == agent and call.tool_name == tool
            for call in self.tool_calls
        )

    def calls_by_agent(self, agent: str) -> list[ToolCall]:
        """Get all tool calls made by a specific agent."""
        if not self.agents_observed:
            raise ValueError("This adapter does not observe agent identity")
        return [c for c in self.tool_calls if c.agent_name == agent]
