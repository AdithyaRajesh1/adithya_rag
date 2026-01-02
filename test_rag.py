import os
import pytest
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from rag import query_monopoly

load_dotenv()

_evaluator_llm_cache = None

def are_responses_equivalent(response1: str, response2: str) -> str:
    """
    Use an LLM to check if two responses are equivalent.
    
    Args:
        response1: First response to compare
        response2: Second response to compare
    
    Returns:
        "true" if the responses are equivalent, "false" otherwise
    """
    global _evaluator_llm_cache
    
    if _evaluator_llm_cache is None:
        _evaluator_llm_cache = OpenAI(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY")
        )
    
    prompt = f"""You are evaluating whether two responses are equivalent in meaning.

Response 1: {response1}

Response 2: {response2}

Determine if these two responses convey the same meaning, even if they use different wording. 
Consider them equivalent if they:
- Express the same core information
- Answer the same question with the same facts
- Have the same intent, even if phrased differently

Respond with ONLY the word "true" if they are equivalent, or "false" if they are not equivalent.
Do not include any other text, explanation, or formatting."""

    try:
        result = _evaluator_llm_cache.complete(prompt)
        response_text = result.text.strip().lower()
        
        if "true" in response_text:
            return "true"
        else:
            return "false"
    except Exception as e:
        print(f"Error in LLM evaluation: {e}")
        return "false"


@pytest.fixture(scope="module")
def query_engine():
    """Set up the RAG system once for all tests."""
    return None

def test_passing_go_amount():
    """Test that passing GO returns information about £200."""
    query = "How much do you get after passing go?"
    result = query_monopoly(query)
    assert "200" in result or "£200" in result, \
        f"Answer should mention £200, got: {result[:100]}"

def test_jail_fine():
    """Test that jail fine question returns £50."""
    query = "How much does it cost to pay the fine to get out of jail?"
    result = query_monopoly(query)
    assert "50" in result or "£50" in result, \
        f"Answer should mention £50, got: {result[:100]}"

def test_three_doubles():
    """Test that three doubles question mentions jail."""
    query = "What happens if you roll doubles three times in a row?"
    result = query_monopoly(query)
    assert "jail" in result.lower(), \
        f"Answer should mention jail, got: {result[:100]}"

def test_three_doubles_llm():
    """Test that three doubles question mentions jail using LLM evaluator."""
    query = "What happens if you roll doubles three times in a row?"
    actual_response = query_monopoly(query)
    
    expected_response = "If you roll doubles three times in succession, you must go to jail immediately."
    
    is_equivalent = are_responses_equivalent(actual_response, expected_response)
    assert is_equivalent == "true", \
        f"Response should be equivalent to expected (mentions going to jail for three doubles). " \
        f"Actual: {actual_response[:200]}"