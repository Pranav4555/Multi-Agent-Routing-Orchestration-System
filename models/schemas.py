"""
Pydantic models for structured outputs and data validation
"""

from pydantic import BaseModel, Field
from typing import Dict, Any,  Optional, List
from enum import Enum


class AgentType(str, Enum):
    """Available agent types"""

    PROFILING = "profiling"
    TICKETING = "ticketing"
    TROUBLESHOOTING = "troubleshooting"
    CUSTOMER_CARE = "customer_care"


class AgentDestination(BaseModel):
    """Agent destination with routing information"""

    name: AgentType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class ExtractedEntities(BaseModel):
    """Entities extracted from user input"""

    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    product_id: Optional[str] = None
    ticket_id: Optional[str] = None
    issue_type: Optional[str] = None
    transaction_id: Optional[str] = None


class RouteDecision(BaseModel):
    """Schema for routing decision output"""

    agent: AgentType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    extracted_entities: ExtractedEntities = Field(default_factory=ExtractedEntities)


class AgentResponse(BaseModel):
    """Response from a specialized agent"""

    agent: str
    response: str
    entities_used: Dict[str, Any]
    success: bool
    error: Optional[str] = None
    processing_time: Optional[float] = None


class RoutingResult(BaseModel):
    """Final result of routing and agent execution"""

    routing_decision: RouteDecision
    agent_response: AgentResponse
    success: bool
    error: Optional[str] = None
    total_processing_time: Optional[float] = None


class UserInput(BaseModel):
    """User input with optional context"""

    message: str
    context: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None


class AgentCapability(BaseModel):
    """Agent capability definition"""

    name: str
    description: str
    keywords: List[str]
    examples: List[str] = Field(default_factory=list)
