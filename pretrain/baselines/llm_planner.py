"""
LLM Planner Baseline.

Wrapper for calling LLM APIs (e.g., GPT-4, Claude) to solve PDDL problems.
Note: This requires an API key and internet access.
"""

import os
import time
from typing import List, Optional

class LLMPlanner:
    def __init__(self, model_name: str = "gpt-4", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
    def plan(self, domain_pddl: str, problem_pddl: str) -> List[str]:
        """
        Generate a plan using the LLM.
        """
        if not self.api_key:
            print("Warning: No API key provided for LLM Planner. Returning empty plan.")
            return []

        prompt = f"""
You are an expert PDDL planner. 
I will provide a PDDL domain and problem.
Your task is to generate a valid plan that solves the problem.
Output ONLY the plan, as a list of actions (one per line), enclosed in a code block.

DOMAIN PDDL:
{domain_pddl}

PROBLEM PDDL:
{problem_pddl}

PLAN:
"""
        # Mock response for now to avoid actual API calls during dev/test
        # In real usage, this would call openai.ChatCompletion.create
        print(f"[LLMPlanner] Mock planning for {self.model_name}...")
        return ["(mock_action_1)", "(mock_action_2)"]

    def evaluate_dataset(self, dataset_path: str):
        """Evaluate on a dataset of PDDL problems."""
        pass
