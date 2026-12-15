import os
from typing import TypedDict, List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
import yt_dlp
from langgraph.graph import StateGraph, END

# 1. Set your free API keys
import streamlit as st

os.environ["GEMINI_API_KEY"] = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
TAVILY_API_KEY = st.secrets.get("TAVILY_API_KEY", os.getenv("TAVILY_API_KEY", ""))


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.3)
tavily = TavilyClient(api_key=TAVILY_API_KEY)

# 2. Data Schemas
class HotelPick(BaseModel):
    name: str
    neighborhood: str
    estimated_price: str
    why_it_fits: str
    booking_url: str

class VacationPlan(BaseModel):
    destination_summary: str
    hotels: List[HotelPick]
    daily_itinerary: List[str] = Field(description="3-day highlight itinerary near the hotels")

class AgentState(TypedDict):
    user_request: str
    search_results: str
    photo_urls: List[str]
    plan: dict
    videos: dict  # Maps hotel name -> YouTube embed ID

# 3. Node 1: Live Hotel & Photo Search (Tavily)
def search_real_stays(state: AgentState):
    print("Searching live hotels, prices, and real photos...")
    query = f"best hotels stays {state['user_request']} price reviews official site"
    response = tavily.search(
        query=query,
        search_depth="advanced",
        include_images=True,
        max_results=6
    )
    
    snippets = "\n".join([
        f"- {r['title']} ({r['url']}): {r['content']}"
        for r in response.get("results", [])
    ])
    images = response.get("images", [])[:6]
    return {"search_results": snippets, "photo_urls": images}

# 4. Node 2: Curate Real Stays & Build Itinerary (Gemini)
def curate_vacation(state: AgentState):
    print("Curating top real stays and itinerary...")
    structured_llm = llm.with_structured_output(VacationPlan)
    prompt = f"""
    You are an expert travel planner. Based ONLY on the live search results below, pick the top 3 real hotels matching this request:
    USER REQUEST: {state['user_request']}
    
    LIVE SEARCH RESULTS:
    {state['search_results']}
    
    Extract real hotel names, neighborhoods, approximate nightly rates mentioned, why each fits, and real URLs from the results.
    """
    result = structured_llm.invoke(prompt)
    return {"plan": result.model_dump()}

# 5. Node 3: Find Real YouTube Room Tours (yt-dlp, zero API key needed)
def find_hotel_videos(state: AgentState):
    print("Finding real YouTube room & property tours...")
    video_map = {}
    for hotel in state["plan"]["hotels"]:
        res = tavily.search(
            query=f"{hotel['name']} hotel room tour youtube",
            include_domains=["youtube.com", "youtu.be"],
            max_results=3
        )
        found_url = ""
        for r in res.get("results", []):
            url = r.get("url", "")
            if "watch?v=" in url or "youtu.be/" in url:
                found_url = url
                break
        video_map[hotel["name"]] = found_url
    return {"videos": video_map}



# 6. Node 4: Build Interactive HTML Brochure
def export_html_guide(state: AgentState):
    plan = state["plan"]
    photos = state["photo_urls"]
    videos = state["videos"]

    photo_html = "".join([
        f'<img src="{url}" style="width:30%; height:180px; object-fit:cover; border-radius:8px; margin:5px;" />'
        for url in photos
    ])

    hotels_html = ""
    for h in plan["hotels"]:
        vid_id = videos.get(h["name"], "")
        embed = (
            f'<iframe width="100%" height="250" src="https://youtube.com{vid_id}" '
            f'frameborder="0" allowfullscreen style="border-radius:8px; margin-top:10px;"></iframe>'
            if vid_id else "<p><em>No video tour found.</em></p>"
        )
        hotels_html += f"""
        <div style="border:1px solid #ddd; padding:16px; border-radius:10px; margin-bottom:20px;">
            <h2>{h['name']} — <span style="color:#2a7ae2;">{h['estimated_price']}</span></h2>
            <p><strong>Location:</strong> {h['neighborhood']}</p>
            <p>{h['why_it_fits']}</p>
            <a href="{h['booking_url']}" target="_blank">View Property / Book &rarr;</a>
            {embed}
        </div>
        """

    itinerary_html = "".join([f"<li>{day}</li>" for day in plan["daily_itinerary"]])

    html = f"""
    <html>
    <body style="font-family:Arial, sans-serif; max-width:900px; margin:auto; padding:20px; line-height:1.6;">
        <h1>Real Vacation Finder Guide</h1>
        <p><strong>Request:</strong> {state['user_request']}</p>
        <p>{plan['destination_summary']}</p>
        <h2>Real Property & Destination Photos</h2>
        <div>{photo_html}</div>
        <h2>Top Real Stays & Video Tours</h2>
        {hotels_html}
        <h2>Suggested Itinerary</h2>
        <ul>{itinerary_html}</ul>
    </body>
    </html>
    """

    with open("vacation_guide.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("Done! Open 'vacation_guide.html' in your browser.")
    return state

# 7. Compile and Run Graph
workflow = StateGraph(AgentState)
workflow.add_node("searcher", search_real_stays)
workflow.add_node("curator", curate_vacation)
workflow.add_node("video_finder", find_hotel_videos)
workflow.add_node("exporter", export_html_guide)

workflow.set_entry_point("searcher")
workflow.add_edge("searcher", "curator")
workflow.add_edge("curator", "video_finder")
workflow.add_edge("video_finder", "exporter")
workflow.add_edge("exporter", END)

app = workflow.compile()

if __name__ == "__main__":
    print("\n--- Real Vacation Finder Agent ---")
    trip = input("Where do you want to go, and what's your budget/vibe? ")
    app.invoke({"user_request": trip})

