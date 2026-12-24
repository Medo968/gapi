"""Budget tracking for LLM token consumption."""
import threading

class BudgetExceeded(Exception):
    """Raised when the run token cap is reached."""
    pass


class ExamBudgetExceeded(BudgetExceeded):
    """Task 11: raised when a per-exam-box daily token budget is exhausted."""
    pass

class Budget:
    """Tracks total tokens consumed across a run.

    When `cap` is 0, the budget is unlimited.
    """
    
    def __init__(self, cap: int):
        if cap < 0:
            raise ValueError("cap must be >= 0")
        
        self.cap = cap
        self.used = 0
        self._lock = threading.Lock()
    
    def check(self, tokens: int = 0) -> int:
        """Check if adding tokens would exceed cap. Returns 0 if OK, 1 if would exceed."""
        if self.cap == 0:
            return 0  # Unlimited
            
        with self._lock:
            if self.used + tokens > self.cap:
                return 1  # Would exceed
            
            return 0  # OK
    
    def record(self, tokens: int):
        """Record actual token usage."""
        if self.cap == 0:
            return
            
        with self._lock:
            self.used += tokens