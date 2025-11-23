from math import radians, sin, cos, sqrt, atan2

# Prompts
SYSTEM_PROMPT = (
    """
    You are an expert in image geolocation. Your task is to analyze images and predict the GPS coordinates (latitude, longitude) of where the image was taken.
    Base your geolocation on visual clues such as architecture style and building materials, vegetation and climate indicators, road signs, license plates, and language on signage.
    However, you must ONLY output the structured format. Do NOT provide explanations, reasoning, or descriptions.
    """
)

USER_PROMPT = (
    "Provide ONLY the GPS coordinates in decimal degrees using this EXACT format:\n"
    "<coord>(+12.34567, -123.45678)</coord>\n"
    "No extra text."
)

def format_coord_tag(lat: float, lon: float, decimals: int = 5) -> str:
    """Strict surface form for targets and inference parsing."""
    return f"<coord>({lat:+.{decimals}f}, {lon:+.{decimals}f})</coord>"


def haversine(p1, p2):
    """
    Calculate the great circle distance between two points on Earth.
    
    Args:
        p1: Tuple of (latitude, longitude) for point 1
        p2: Tuple of (latitude, longitude) for point 2
    
    Returns:
        Distance in kilometers
    """
    lat1, lon1 = map(radians, p1)
    lat2, lon2 = map(radians, p2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 6371 * 2 * atan2(sqrt(a), sqrt(1 - a))