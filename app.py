import streamlit as st
from urllib.parse import urljoin
from vacation_agent import app as vacation_graph

st.set_page_config(page_title="Real Vacation Finder AI", page_icon="✈️", layout="wide")

st.title("✈️ Real Vacation Finder AI Agent")
st.markdown("Enter your dream trip below to search live hotels, real photos, and YouTube room tours.")

# 1. Input Form
with st.form("vacation_form"):
    user_query = st.text_input(
        "Where do you want to go, and what is your budget/vibe?",
        placeholder="e.g., Boutique beachfront hotel in Tulum under $300/night for 3 days"
    )
    submitted = st.form_submit_button("Find Real Stays & Tours")

# 2. Run Agent & Render Results
if submitted:
    if not user_query.strip():
        st.warning("Please enter a destination or trip description first.")
    else:
        with st.spinner("Searching live hotels, curating stays, and finding YouTube tours..."):
            result = vacation_graph.invoke({"user_request": user_query})

        plan = result["plan"]
        photos = result.get("photo_urls", [])
        videos = result.get("videos", {})

        # Overview
        st.subheader("Destination Overview")
        st.write(plan["destination_summary"])

        # Real Photos Gallery
        if photos:
            st.subheader("Real Property & Destination Photos")
            cols = st.columns(3)
            for idx, url in enumerate(photos):
                with cols[idx % 3]:
                    st.image(url, use_container_width=True)

        # Top Hotel Picks + Embedded YouTube Tours
        st.subheader("Top Real Stays & Room Tours")
        for hotel in plan["hotels"]:
            with st.container(border=True):
                col1, col2 = st.columns([1.2, 1])
                with col1:
                    st.markdown(f"### {hotel['name']} — :blue[{hotel['estimated_price']}]")
                    st.markdown(f"**Neighborhood:** {hotel['neighborhood']}")
                    st.write(hotel["why_it_fits"])
                    st.link_button("View Property / Book →", hotel["booking_url"])
                with col2:
                    vid_url = videos.get(hotel["name"], "")
                    if vid_url:
                        if not vid_url.startswith("http"):
                            vid_url = urljoin("https://youtu.be", vid_url)
                        st.caption(f"Debug link: {vid_url}")
                        st.video(vid_url)
                        st.link_button("Open Video on YouTube ↗", vid_url)
                    else:
                        st.info("No YouTube room tour found for this property.")

        # Itinerary
        st.subheader("Suggested Itinerary")
        for day in plan["daily_itinerary"]:
            st.markdown(f"- {day}")

        # Downloadable HTML Backup
        with open("vacation_guide.html", "rb") as file:
            st.download_button(
                label="Download Offline HTML Guide",
                data=file,
                file_name="vacation_guide.html",
                mime="text/html"
            )
