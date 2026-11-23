"""Errors that distinguish unusable environment content from invariants."""


class EnvironmentContentError(ValueError):
    """A bounded environment task returned unusable content.

    The response is a frozen empty environment result, not a User or policy
    failure.  Invariants such as canonical-profile divergence deliberately use
    their own exception classes and must still stop execution.
    """

    def __init__(self, message, *, stage=None):
        super().__init__(message)
        self.stage = stage

