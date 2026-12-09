"""Class colours shared by every figure and page: drumming blue, song orange, call green.

The dashboard (viz_assets/viz_page.html, --c0..--c2), the sound atlas, the progress report and book
figures, the talk kit, the demo figures, the learning curve and the annotator all take them from here
(a test checks that no script defines its own and that the dashboard CSS matches).
"""
CLASS_COLOURS = {"Drumming": "#2a78d6", "Song": "#eb6834", "Call": "#1baf7a"}   # categorical slots 1-3
