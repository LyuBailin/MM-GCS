from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

class TavilyService:
    def __init__(self):
        self.client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    def search_nccn_guidelines(self, query):
        """搜索 NCCN 胃癌指南"""
        response = self.client.search(
            query=f"NCCN gastric cancer guidelines {query}",
            search_depth="advanced",
            max_results=5
        )
        return response