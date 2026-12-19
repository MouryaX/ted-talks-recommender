"""Practical Streamlit UI smoke test using AppTest (run outside sandbox)."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(r"C:\ted-talks-recommender")
sys.path.insert(0, str(ROOT))

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
at.run()
assert not at.exception, f"Home error: {at.exception}"
print("[PASS] Home page rendered cleanly.")

at.sidebar.radio[0].set_value("Content-Based").run()
at.button[0].click().run()
assert not at.exception, f"Content-Based error: {at.exception}"
print("[PASS] Content-Based search rendered cleanly.")

at.sidebar.radio[0].set_value("Collaborative Filtering").run()
at.button[0].click().run()
assert not at.exception, f"CF error: {at.exception}"
print("[PASS] Collaborative Filtering rendered cleanly.")

at.sidebar.radio[0].set_value("Hybrid Personalized").run()
at.button[0].click().run()
assert not at.exception, f"Hybrid error: {at.exception}"
print("[PASS] Hybrid Personalized rendered cleanly.")

at.sidebar.radio[0].set_value("My Profile & Ratings").run()
at.button[0].click().run()
assert not at.exception, f"Profile error: {at.exception}"
print("[PASS] My Profile & Ratings rendered cleanly.")

print("\nALL 5 STREAMLIT UI PAGES PASSED SMOKE TEST!")
