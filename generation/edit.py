"""State of one request to /generate/, shared by its steps."""
from dataclasses import dataclass, field


class GenerationError(Exception):
    """Ends the request with this status and a message for the browser."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Edit:
    operation: str
    prompt: str
    schema_text: str | None  # as received
    classes: list[str]       # selected
    associations: list[str]  # selected, without the Relationship and Predicate suffixes
    schema: dict = field(default_factory=dict)      # parsed; the handlers change it in place
    targets: list[str] = field(default_factory=list)    # what to write guidelines for
    shareable: dict = field(default_factory=dict)       # candidates for a superclass

    @property
    def blocks(self):
        return self.schema["classes"]

    @property
    def relationships(self):
        return [name + "Relationship" for name in self.associations]

    @property
    def predicates(self):
        return [name + "Predicate" for name in self.associations]
