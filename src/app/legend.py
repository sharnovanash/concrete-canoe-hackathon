"""A Leaflet legend control for folium that needs no external JS (branca's legend pulls d3 from a CDN)."""
import json

from branca.element import MacroElement
from jinja2 import Template


class HtmlLegend(MacroElement):
    _template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
            var legend = L.control({position: {{ this.position|tojson }}});
            legend.onAdd = function() {
                var div = L.DomUtil.create('div', 'app-legend');
                div.innerHTML = {{ this.html_json }};
                return div;
            };
            legend.addTo({{ this._parent.get_name() }});
        })();
        {% endmacro %}
    """)

    def __init__(self, html: str, position: str = "bottomright"):
        super().__init__()
        self._name = "HtmlLegend"
        self.html_json = json.dumps(html)
        self.position = position
