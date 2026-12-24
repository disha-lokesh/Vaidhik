# Hexagon pattern, heading fix and login animation

Includes everything from `new_look_patch`, `login_logo_patch`, `pattern_motion_patch` and `hexagon_pattern_patch`, so this is the only one you need.

- **pip install:** not needed
- **Re-embed:** not needed
- **Retrain:** not needed
- **Not touched:** `.venv/`, `artifacts/`, `models/`, `reports/`, `data_work/`, `training_data/`, `docs/`, `README.md`

## Files

- Replaced: `app.py`, `style.css`, `vaidhai/highlight.py`, `.streamlit/config.toml`
- New: `static/logo.svg`, `static/logo.png`, `static/fonts/`

## What changed

- Fixed: the "Client A" heading was cut off by Streamlit's top bar when the sidebar was closed.
- A very light pattern of interlocking hexagon bands behind the pages, drawn in code in `style.css`. To change its strength, edit `0.55` in the `--veil` line. To remove it, delete the `[data-testid="stMain"]` line in `style.css`.
- The login page opens with the logo being drawn. It stays still if "Reduce motion" is on in macOS.
- A login page with one button. It checks no password and says so on the page. "Log out" is in the sidebar.
- The app is called Vaidhik on screen. To change it, edit `APP_NAME` near the top of `app.py`.
- The logo is the Devanagari letter for "vai", drawn from Noto Serif Devanagari (SIL Open Font License).
- The `vaidhai` folder and package keep their names, so every command still works.
