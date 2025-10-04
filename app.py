from flask import Flask, render_template, jsonify, request
import ee
import geemap
import json

# --- GOOGLE EARTH ENGINE AUTHENTICATION ---
try:
    ee.Initialize(project='fleet-parser-471811-m4')
 # Automatically uses your authenticated account
    print("✅ Google Earth Engine initialized successfully.")
except Exception as e:
    print(f"❌ Earth Engine initialization failed: {e}")
    print("Run 'earthengine authenticate' and 'earthengine set_project <PROJECT_ID>' before starting the server.")
    exit()

# --- FLASK INITIALIZATION ---
app = Flask(__name__)

# --- GEE DATA PARAMETERS ---
CITY_COORDINATES = [74.3587, 31.5204]  # Lahore, Pakistan
REGION = ee.Geometry.Point(CITY_COORDINATES).buffer(30000)  # 30 km buffer

LST_VIS_PARAMS = {
    'min': 25, 'max': 45,
    'palette': ['#0000ff', '#00ffff', '#ffff00', '#ff0000', '#800000']
}

NDVI_VIS_PARAMS = {
    'min': 0.0, 'max': 0.8,
    'palette': [
        '#FFFFFF', '#CE7E45', '#DF923D', '#F1B555', '#FCD163', '#99B718',
        '#74A901', '#66A000', '#529400', '#3E8601', '#207401', '#056201',
        '#004C00', '#023B01', '#012E01', '#011D01', '#011301'
    ]
}

# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/map-layers/<layer_name>')
def get_map_layer(layer_name):
    try:
        if layer_name == 'lst':
            image = ee.ImageCollection('MODIS/006/MOD11A2') \
                .filterDate('2024-05-01', '2024-08-31') \
                .mean().select('LST_Day_1km') \
                .multiply(0.02).subtract(273.15).clip(REGION)
            vis_params = LST_VIS_PARAMS

        elif layer_name == 'ndvi':
            image = ee.ImageCollection('MODIS/006/MOD13A1') \
                .filterDate('2024-05-01', '2024-08-31') \
                .mean().select('NDVI') \
                .multiply(0.0001).clip(REGION)
            vis_params = NDVI_VIS_PARAMS

        else:
            return jsonify({"error": "Layer not found"}), 404

        map_id = image.getMapId(vis_params)
        tile_url = map_id['tile_fetcher'].url_format
        return jsonify({'tile_url': tile_url})

    except Exception as e:
        return jsonify({"error": f"Failed to generate layer: {str(e)}"}), 500


@app.route('/api/analyze-polygon', methods=['POST'])
def analyze_polygon():
    data = request.get_json()
    if not data or 'geometry' not in data:
        return jsonify({"error": "Invalid GeoJSON"}), 400

    try:
        user_feature = ee.Feature(data['geometry'])
        user_fc = ee.FeatureCollection([user_feature])

        # LST Image
        lst = ee.ImageCollection('MODIS/006/MOD11A2') \
            .filterDate('2024-05-01', '2024-08-31') \
            .mean().select('LST_Day_1km') \
            .multiply(0.02).subtract(273.15).rename('LST')

        # NDVI Image
        ndvi = ee.ImageCollection('MODIS/006/MOD13A1') \
            .filterDate('2024-05-01', '2024-08-31') \
            .mean().select('NDVI') \
            .multiply(0.0001).rename('NDVI')

        combined = lst.addBands(ndvi)

        stats = geemap.zonal_stats(
            in_zone_data=user_fc,
            in_value_raster=combined,
            stat_type='MEAN',
            scale=250
        ).getInfo()

        props = stats['features'][0]['properties']
        avg_temp = props.get('LST')
        avg_ndvi = props.get('NDVI')

        # Simple cooling model: higher NDVI = more cooling
        cooling_effect = 0
        if avg_ndvi is not None and avg_ndvi > 0:
            cooling_effect = avg_ndvi * 5  # e.g. NDVI 0.3 → 1.5°C cooling

        return jsonify({
            'avg_temp_celsius': round(avg_temp, 2) if avg_temp else "N/A",
            'avg_ndvi': round(avg_ndvi, 4) if avg_ndvi else "N/A",
            'simulated_temp_reduction_celsius': round(cooling_effect, 2),
            'proposed_action': "Adding green spaces here may reduce the area's surface temperature."
        })

    except Exception as e:
        return jsonify({"error": f"Error during analysis: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=True)
