from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# EnviroCast — Open-Meteo Weather, Air Quality, Geocoding, Cache & Logger
logger = logging.getLogger("smart_city.api")

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_JSON = CACHE_DIR / "live_api_cache.json"
CACHE_CSV = CACHE_DIR / "live_api_cache.csv"
AUTO_LOG_CSV = BASE_DIR / "airguard_5min_history.csv"
DB_PATH = BASE_DIR / "smog_advisor.db"
LOG_RETENTION_DAYS: int = 30

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
SENSOR_COMMUNITY_PK_URL = "https://data.sensor.community/airrohr/v1/filter/country=PK"
WAQI_GEO_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"
IP_GEO_URL = "http://ip-api.com/json/?fields=status,city,regionName,countryCode,lat,lon"
IP_GEO_HTTPS_URL = "https://ipwho.is/"
IP_GEO_IPAPI_URL = "https://ipapi.co/json/"

PKT_TZ = ZoneInfo("Asia/Karachi")
UTC_TZ = ZoneInfo("UTC")

CITIES: dict[str, dict[str, Any]] = {
    "Islamabad": {"id": "PK-ISB", "lat": 33.6844, "lon": 73.0479, "code": "ISB", "province": "Islamabad Capital Territory", "tier": "major"},
    "Lahore": {"id": "PK-LHR", "lat": 31.5204, "lon": 74.3587, "code": "LHR", "province": "Punjab", "tier": "major"},
    "Karachi": {"id": "PK-KHI", "lat": 24.8607, "lon": 67.0011, "code": "KHI", "province": "Sindh", "tier": "major"},
    "Rawalpindi": {"id": "PK-RWP", "lat": 33.5651, "lon": 73.0169, "code": "RWP", "province": "Punjab", "tier": "major"},
    "Faisalabad": {"id": "PK-FSD", "lat": 31.4504, "lon": 73.1350, "code": "FSD", "province": "Punjab", "tier": "major"},
    "Multan": {"id": "PK-MUL", "lat": 30.1575, "lon": 71.5249, "code": "MUL", "province": "Punjab", "tier": "major"},
    "Bahawalpur": {"id": "PK-BWP", "lat": 29.3956, "lon": 71.6836, "code": "BWP", "province": "Punjab", "tier": "major"},
    "Peshawar": {"id": "PK-PEW", "lat": 34.0151, "lon": 71.5249, "code": "PEW", "province": "Khyber Pakhtunkhwa", "tier": "major"},
    "Quetta": {"id": "PK-UET", "lat": 30.1798, "lon": 66.9750, "code": "UET", "province": "Balochistan", "tier": "major"},
    "Gujranwala": {"id": "PK-GUJ", "lat": 32.1877, "lon": 74.1945, "code": "GUJ", "province": "Punjab", "tier": "major"},
    "Sialkot": {"id": "PK-SKT", "lat": 32.4945, "lon": 74.5229, "code": "SKT", "province": "Punjab", "tier": "major"},
    "Hyderabad": {"id": "PK-HDD", "lat": 25.3960, "lon": 68.3578, "code": "HDD", "province": "Sindh", "tier": "major"},
    "Sargodha": {"id": "PK-SGD", "lat": 32.0836, "lon": 72.6711, "code": "SGD", "province": "Punjab", "tier": "major"},
    "Sukkur": {"id": "PK-SKZ", "lat": 27.7052, "lon": 68.8574, "code": "SKZ", "province": "Sindh", "tier": "major"},
    "Abbottabad": {"id": "PK-ABT", "lat": 34.1688, "lon": 73.2215, "code": "ABT", "province": "Khyber Pakhtunkhwa", "tier": "major"},
    "Murree": {"id": "PK-MUR", "lat": 33.9070, "lon": 73.3943, "code": "MUR", "province": "Punjab", "tier": "major"},
    "Swat": {"id": "PK-SWT", "lat": 34.7717, "lon": 72.3602, "code": "SWT", "province": "Khyber Pakhtunkhwa", "tier": "major"},
    "Gilgit": {"id": "PK-GIL", "lat": 35.9208, "lon": 74.3080, "code": "GIL", "province": "Gilgit-Baltistan", "tier": "major"},
    "Skardu": {"id": "PK-SKD", "lat": 35.2971, "lon": 75.6333, "code": "SKD", "province": "Gilgit-Baltistan", "tier": "major"},
    "Muzaffarabad": {"id": "PK-MZF", "lat": 34.3700, "lon": 73.4711, "code": "MZF", "province": "Azad Jammu & Kashmir", "tier": "major"},
    "Gwadar": {"id": "PK-GWD", "lat": 25.1264, "lon": 62.3225, "code": "GWD", "province": "Balochistan", "tier": "major"},
    "Mardan": {"id": "PK-MDN", "lat": 34.1986, "lon": 72.0404, "code": "MDN", "province": "Khyber Pakhtunkhwa", "tier": "major"},
    "Rahim Yar Khan": {"id": "PK-RYK", "lat": 28.4202, "lon": 70.2952, "code": "RYK", "province": "Punjab", "tier": "major"},
    "Dera Ghazi Khan": {"id": "PK-DGK", "lat": 30.0561, "lon": 70.6348, "code": "DGK", "province": "Punjab", "tier": "major"},
    "Sahiwal": {"id": "PK-SWL", "lat": 30.6682, "lon": 73.1114, "code": "SWL", "province": "Punjab", "tier": "major"},
    "Gujrat": {"id": "PK-GJT", "lat": 32.5731, "lon": 74.0789, "code": "GJT", "province": "Punjab", "tier": "major"},
    "Chitral": {"id": "PK-CHT", "lat": 35.8518, "lon": 71.7864, "code": "CHT", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Hunza": {"id": "PK-HNZ", "lat": 36.3167, "lon": 74.6500, "code": "HNZ", "province": "Gilgit-Baltistan", "tier": "regional"},
    "Chilas": {"id": "PK-CHL", "lat": 35.4206, "lon": 74.0967, "code": "CHL", "province": "Gilgit-Baltistan", "tier": "regional"},
    "Gahkuch": {"id": "PK-GHK", "lat": 36.1764, "lon": 73.7631, "code": "GHK", "province": "Gilgit-Baltistan", "tier": "regional"},
    "Khaplu": {"id": "PK-KHP", "lat": 35.1617, "lon": 76.3372, "code": "KHP", "province": "Gilgit-Baltistan", "tier": "regional"},
    "Astore": {"id": "PK-AST", "lat": 35.3667, "lon": 74.8500, "code": "AST", "province": "Gilgit-Baltistan", "tier": "regional"},
    "Mirpur (AJK)": {"id": "PK-MRP", "lat": 33.1484, "lon": 73.7518, "code": "MRP", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Kotli": {"id": "PK-KTL", "lat": 33.5156, "lon": 73.9019, "code": "KTL", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Rawalakot": {"id": "PK-RKT", "lat": 33.8578, "lon": 73.7604, "code": "RKT", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Bagh": {"id": "PK-BGH", "lat": 33.9803, "lon": 73.7747, "code": "BGH", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Bhimber": {"id": "PK-BHM", "lat": 32.9746, "lon": 74.0794, "code": "BHM", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Athmuqam (Neelum)": {"id": "PK-NLM", "lat": 34.5881, "lon": 73.9061, "code": "NLM", "province": "Azad Jammu & Kashmir", "tier": "regional"},
    "Mansehra": {"id": "PK-MNS", "lat": 34.3313, "lon": 73.1980, "code": "MNS", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Swabi": {"id": "PK-SWB", "lat": 34.1202, "lon": 72.4698, "code": "SWB", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Charsadda": {"id": "PK-CHD", "lat": 34.1494, "lon": 71.7428, "code": "CHD", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Nowshera": {"id": "PK-NSH", "lat": 34.0158, "lon": 71.9747, "code": "NSH", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Haripur": {"id": "PK-HPR", "lat": 33.9946, "lon": 72.9341, "code": "HPR", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Timergara (Dir)": {"id": "PK-DIR", "lat": 34.8281, "lon": 71.8417, "code": "DIR", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Kohat": {"id": "PK-KHT", "lat": 33.5889, "lon": 71.4429, "code": "KHT", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Bannu": {"id": "PK-BNU", "lat": 32.9861, "lon": 70.6042, "code": "BNU", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Dera Ismail Khan": {"id": "PK-DIK", "lat": 31.8326, "lon": 70.9024, "code": "DIK", "province": "Khyber Pakhtunkhwa", "tier": "regional"},
    "Attock": {"id": "PK-ATK", "lat": 33.7687, "lon": 72.3607, "code": "ATK", "province": "Punjab", "tier": "regional"},
    "Jhelum": {"id": "PK-JHL", "lat": 32.9331, "lon": 73.7264, "code": "JHL", "province": "Punjab", "tier": "regional"},
    "Chakwal": {"id": "PK-CHK", "lat": 32.9328, "lon": 72.8630, "code": "CHK", "province": "Punjab", "tier": "regional"},
    "Kasur": {"id": "PK-KSR", "lat": 31.1179, "lon": 74.4408, "code": "KSR", "province": "Punjab", "tier": "regional"},
    "Sheikhupura": {"id": "PK-SKP", "lat": 31.7167, "lon": 73.9850, "code": "SKP", "province": "Punjab", "tier": "regional"},
    "Okara": {"id": "PK-OKR", "lat": 30.8090, "lon": 73.4508, "code": "OKR", "province": "Punjab", "tier": "regional"},
    "Jhang": {"id": "PK-JHG", "lat": 31.2781, "lon": 72.3317, "code": "JHG", "province": "Punjab", "tier": "regional"},
    "Bahawalnagar": {"id": "PK-BWN", "lat": 29.9987, "lon": 73.2536, "code": "BWN", "province": "Punjab", "tier": "regional"},
    "Vehari": {"id": "PK-VHR", "lat": 30.0452, "lon": 72.3489, "code": "VHR", "province": "Punjab", "tier": "regional"},
    "Khanewal": {"id": "PK-KWL", "lat": 30.3017, "lon": 71.9321, "code": "KWL", "province": "Punjab", "tier": "regional"},
    "Chiniot": {"id": "PK-CNT", "lat": 31.7200, "lon": 72.9789, "code": "CNT", "province": "Punjab", "tier": "regional"},
    "Mianwali": {"id": "PK-MWI", "lat": 32.5839, "lon": 71.5370, "code": "MWI", "province": "Punjab", "tier": "regional"},
    "Larkana": {"id": "PK-LRK", "lat": 27.5570, "lon": 68.2028, "code": "LRK", "province": "Sindh", "tier": "regional"},
    "Nawabshah": {"id": "PK-NWS", "lat": 26.2442, "lon": 68.4100, "code": "NWS", "province": "Sindh", "tier": "regional"},
    "Mirpur Khas": {"id": "PK-MPK", "lat": 25.5276, "lon": 69.0159, "code": "MPK", "province": "Sindh", "tier": "regional"},
    "Thatta": {"id": "PK-THT", "lat": 24.7475, "lon": 67.9235, "code": "THT", "province": "Sindh", "tier": "regional"},
    "Badin": {"id": "PK-BDN", "lat": 24.6558, "lon": 68.8383, "code": "BDN", "province": "Sindh", "tier": "regional"},
    "Jacobabad": {"id": "PK-JCB", "lat": 28.2810, "lon": 68.4388, "code": "JCB", "province": "Sindh", "tier": "regional"},
    "Shikarpur": {"id": "PK-SHK", "lat": 27.9570, "lon": 68.6379, "code": "SHK", "province": "Sindh", "tier": "regional"},
    "Khairpur": {"id": "PK-KHP2", "lat": 27.5295, "lon": 68.7592, "code": "KPR", "province": "Sindh", "tier": "regional"},
    "Turbat": {"id": "PK-TUK", "lat": 26.0031, "lon": 63.0544, "code": "TUK", "province": "Balochistan", "tier": "regional"},
    "Khuzdar": {"id": "PK-KDD", "lat": 27.8000, "lon": 66.6167, "code": "KDD", "province": "Balochistan", "tier": "regional"},
    "Ziarat": {"id": "PK-ZRT", "lat": 30.3820, "lon": 67.7256, "code": "ZRT", "province": "Balochistan", "tier": "regional"},
    "Zhob": {"id": "PK-ZHB", "lat": 31.3417, "lon": 69.4486, "code": "ZHB", "province": "Balochistan", "tier": "regional"},
    "Chaman": {"id": "PK-CHM", "lat": 30.9210, "lon": 66.4597, "code": "CHM", "province": "Balochistan", "tier": "regional"},
    "Sibi": {"id": "PK-SBI", "lat": 29.5430, "lon": 67.8773, "code": "SBI", "province": "Balochistan", "tier": "regional"},
    "Loralai": {"id": "PK-LRL", "lat": 30.3705, "lon": 68.5979, "code": "LRL", "province": "Balochistan", "tier": "regional"},
    "Kalat": {"id": "PK-KLT", "lat": 29.0266, "lon": 66.5900, "code": "KLT", "province": "Balochistan", "tier": "regional"},
    "Lahore Cantt": {"id": "PK-LHC", "lat": 31.4826, "lon": 74.3792, "code": "LHC", "province": "Punjab", "tier": "area"},
    "Karachi Clifton": {"id": "PK-KHC", "lat": 24.8138, "lon": 67.0300, "code": "KHC", "province": "Sindh", "tier": "area"},
}

CITY_AREAS: dict[str, list[dict[str, Any]]] = {
    "Islamabad": [
        {"area": "F-6 Markaz", "lat": 33.7294, "lon": 73.0762},
        {"area": "F-7 Jinnah Super", "lat": 33.7215, "lon": 73.0561},
        {"area": "F-8 Markaz", "lat": 33.7104, "lon": 73.0389},
        {"area": "F-10 Markaz", "lat": 33.6943, "lon": 73.0110},
        {"area": "Blue Area", "lat": 33.7077, "lon": 73.0561},
        {"area": "G-9 Karachi Company", "lat": 33.6889, "lon": 73.0315},
        {"area": "G-11 Markaz", "lat": 33.6683, "lon": 72.9969},
        {"area": "E-11 Sector", "lat": 33.6987, "lon": 72.9718},
        {"area": "I-8 Markaz", "lat": 33.6682, "lon": 73.0749},
        {"area": "I-10 Industrial", "lat": 33.6493, "lon": 73.0369},
        {"area": "DHA Phase 2", "lat": 33.5245, "lon": 73.1583},
        {"area": "Margalla Hills / Daman-e-Koh", "lat": 33.7392, "lon": 73.0554},
    ],
    "Lahore": [
        {"area": "Gulberg III", "lat": 31.5112, "lon": 74.3490},
        {"area": "DHA Phase 5", "lat": 31.4676, "lon": 74.4050},
        {"area": "Model Town", "lat": 31.4832, "lon": 74.3257},
        {"area": "Johar Town", "lat": 31.4697, "lon": 74.2728},
        {"area": "Walled City / Data Darbar", "lat": 31.5767, "lon": 74.3037},
        {"area": "Mall Road", "lat": 31.5546, "lon": 74.3312},
        {"area": "Shahdara", "lat": 31.6214, "lon": 74.2943},
        {"area": "Lahore Cantt", "lat": 31.4826, "lon": 74.3792},
        {"area": "Bahria Town Lahore", "lat": 31.3679, "lon": 74.1811},
        {"area": "Iqbal Town", "lat": 31.5126, "lon": 74.2845},
    ],
    "Karachi": [
        {"area": "Clifton Block 4", "lat": 24.8138, "lon": 67.0300},
        {"area": "DHA Phase 6", "lat": 24.7937, "lon": 67.0644},
        {"area": "Saddar Town", "lat": 24.8607, "lon": 67.0291},
        {"area": "Gulshan-e-Iqbal", "lat": 24.9204, "lon": 67.0942},
        {"area": "North Nazimabad", "lat": 24.9372, "lon": 67.0423},
        {"area": "Korangi Industrial", "lat": 24.8358, "lon": 67.1319},
        {"area": "Landhi Town", "lat": 24.8473, "lon": 67.1947},
        {"area": "Malir Cantt", "lat": 24.9410, "lon": 67.2072},
        {"area": "SITE Industrial Area", "lat": 24.9016, "lon": 66.9890},
        {"area": "Bahria Town Karachi", "lat": 25.0616, "lon": 67.3264},
    ],
    "Sargodha": [
        {"area": "Satellite Town", "lat": 32.0748, "lon": 72.6901},
        {"area": "University Road", "lat": 32.0715, "lon": 72.6819},
        {"area": "Civil Lines", "lat": 32.0839, "lon": 72.6687},
        {"area": "Model Town", "lat": 32.0882, "lon": 72.6584},
        {"area": "Sargodha Cantt", "lat": 32.0544, "lon": 72.6712},
        {"area": "Factory Area", "lat": 32.0928, "lon": 72.6775},
        {"area": "Club Road", "lat": 32.0812, "lon": 72.6736},
        {"area": "Kot Farid / Bypass", "lat": 32.1045, "lon": 72.6502},
    ],
    "Rawalpindi": [
        {"area": "Saddar Bazaar", "lat": 33.5973, "lon": 73.0517},
        {"area": "Chaklala Scheme III", "lat": 33.5812, "lon": 73.0827},
        {"area": "Satellite Town", "lat": 33.6334, "lon": 73.0695},
        {"area": "Bahria Town Phase 7", "lat": 33.4955, "lon": 73.0956},
        {"area": "Raja Bazaar", "lat": 33.6143, "lon": 73.0548},
        {"area": "Murree Road / Faizabad", "lat": 33.6615, "lon": 73.0838},
        {"area": "Peshawar Road", "lat": 33.6062, "lon": 73.0054},
    ],
    "Faisalabad": [
        {"area": "D Ground", "lat": 31.4092, "lon": 73.1066},
        {"area": "Peoples Colony", "lat": 31.4046, "lon": 73.1121},
        {"area": "Clock Tower", "lat": 31.4187, "lon": 73.0791},
        {"area": "Madina Town", "lat": 31.4258, "lon": 73.1180},
        {"area": "Jaranwala Road", "lat": 31.4002, "lon": 73.1489},
        {"area": "Sargodha Road", "lat": 31.4712, "lon": 73.0924},
        {"area": "M3 Industrial Estate", "lat": 31.5920, "lon": 73.2490},
    ],
    "Multan": [
        {"area": "Multan Cantt", "lat": 30.1912, "lon": 71.4418},
        {"area": "Bosan Road", "lat": 30.2392, "lon": 71.4820},
        {"area": "Gulgasht Colony", "lat": 30.2236, "lon": 71.4743},
        {"area": "Model Town", "lat": 30.2054, "lon": 71.4910},
        {"area": "Shah Rukn-e-Alam", "lat": 30.1815, "lon": 71.4998},
        {"area": "Industrial Estate", "lat": 30.0956, "lon": 71.4465},
        {"area": "DHA Multan", "lat": 30.2961, "lon": 71.5472},
    ],
    "Bahawalpur": [
        {"area": "Model Town A", "lat": 29.3910, "lon": 71.6761},
        {"area": "Satellite Town", "lat": 29.3819, "lon": 71.6938},
        {"area": "Baghdad-ul-Jadid Campus", "lat": 29.3783, "lon": 71.7582},
        {"area": "Fareed Gate", "lat": 29.4036, "lon": 71.6814},
        {"area": "Bahawalpur Cantt", "lat": 29.3792, "lon": 71.6624},
        {"area": "Yazman Road", "lat": 29.3652, "lon": 71.7031},
    ],
    "Peshawar": [
        {"area": "Hayatabad", "lat": 33.9721, "lon": 71.4394},
        {"area": "University Town", "lat": 33.9985, "lon": 71.4867},
        {"area": "Saddar", "lat": 34.0005, "lon": 71.5425},
        {"area": "Gulbahar", "lat": 34.0102, "lon": 71.5728},
        {"area": "Karkhano Market", "lat": 33.9936, "lon": 71.4259},
        {"area": "Warsak Road", "lat": 34.0518, "lon": 71.5034},
    ],
    "Quetta": [
        {"area": "Jinnah Road", "lat": 30.1832, "lon": 67.0014},
        {"area": "Quetta Cantt", "lat": 30.2098, "lon": 67.0185},
        {"area": "Satellite Town", "lat": 30.1538, "lon": 66.9938},
        {"area": "Sariab Road", "lat": 30.1411, "lon": 66.9830},
        {"area": "Hanna Valley", "lat": 30.2564, "lon": 67.1083},
        {"area": "Samungli Road", "lat": 30.2280, "lon": 66.9392},
    ],
    "Gujranwala": [
        {"area": "Satellite Town", "lat": 32.1617, "lon": 74.1883},
        {"area": "Model Town", "lat": 32.1774, "lon": 74.1991},
        {"area": "DC Colony", "lat": 32.2286, "lon": 74.1652},
        {"area": "GT Road Industrial", "lat": 32.1422, "lon": 74.2054},
        {"area": "People's Colony", "lat": 32.1712, "lon": 74.1725},
    ],
    "Sialkot": [
        {"area": "Sialkot Cantt", "lat": 32.5110, "lon": 74.5390},
        {"area": "Model Town", "lat": 32.4956, "lon": 74.5442},
        {"area": "Paris Road", "lat": 32.4922, "lon": 74.5240},
        {"area": "Small Industrial Estate", "lat": 32.4732, "lon": 74.5048},
        {"area": "Sambrial Road", "lat": 32.4820, "lon": 74.4320},
    ],
    "Hyderabad": [
        {"area": "Latifabad Unit 7", "lat": 25.3672, "lon": 68.3474},
        {"area": "Qasimabad", "lat": 25.3945, "lon": 68.3292},
        {"area": "Saddar", "lat": 25.3886, "lon": 68.3688},
        {"area": "Auto Bhan Road", "lat": 25.3771, "lon": 68.3526},
        {"area": "SITE Industrial Area", "lat": 25.3520, "lon": 68.3990},
    ],
}

WMO_WEATHER_CODES: dict[int, tuple[str, str]] = {
    0: ("Sunny / Clear", "☀️"),
    1: ("Mostly Sunny", "🌤️"),
    2: ("Partly Cloudy", "⛅"),
    3: ("Cloudy", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Freezing Fog", "🌫️"),
    51: ("Light Drizzle", "🌦️"),
    53: ("Drizzle", "🌦️"),
    55: ("Heavy Drizzle", "🌧️"),
    56: ("Freezing Drizzle", "🌧️"),
    57: ("Dense Freezing Drizzle", "🌧️"),
    61: ("Light Rain", "🌦️"),
    63: ("Rain", "🌧️"),
    65: ("Heavy Rain", "🌧️"),
    66: ("Light Freezing Rain", "🌧️"),
    67: ("Heavy Freezing Rain", "🌧️"),
    71: ("Light Snow", "🌨️"),
    73: ("Snow", "❄️"),
    75: ("Heavy Snow", "❄️"),
    77: ("Snow Grains", "🌨️"),
    80: ("Light Showers", "🌦️"),
    81: ("Rain Showers", "🌧️"),
    82: ("Heavy Showers", "⛈️"),
    85: ("Light Snow Showers", "🌨️"),
    86: ("Heavy Snow Showers", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm & Hail", "⛈️"),
    99: ("Severe Thunderstorm", "⛈️"),
}

FRAME_COLUMNS: list[str] = [
    "station_id",
    "city",
    "timestamp",
    "pm2_5",
    "pm10",
    "dust",
    "us_aqi",
    "european_aqi",
    "wind_speed",
    "wind_direction",
    "wind_gusts",
    "temperature",
    "apparent_temperature",
    "humidity",
    "surface_pressure",
    "cloud_cover",
    "precipitation",
    "rain",
    "snowfall",
    "visibility",
    "uv_index",
    "weather_code",
    "data_origin",
]

LOG_COLUMNS: list[str] = [
    "record_id",
    "timestamp_utc",
    "timestamp_pkt",
    "city_id",
    "city_name",
    "province",
    "latitude",
    "longitude",
    "location_type",
    "aqi",
    "pm25",
    "pm10",
    "dust",
    "temperature",
    "apparent_temperature",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation",
    "pressure",
    "cloud_cover",
    "uv_index",
    "data_source",
    "source_timestamp",
    "data_status",
]


@dataclass
class LiveResult:
    city: str
    frame: pd.DataFrame
    daily_wx: pd.DataFrame
    mode: str
    source_label: str
    message: str
    now_pkt: str
    api_fetched_pkt: str
    lat: float
    lon: float
    current: dict[str, Any] = field(default_factory=dict)
    raw_payload: dict[str, Any] = field(default_factory=dict)

    @property
    def is_live(self) -> bool:
        return self.mode == "live"


@dataclass
class WeatherForecastResult:
    """Alag Weather API result structure (sirf weather data, koi smog/AQI mix nahi)."""

    city: str
    lat: float
    lon: float
    requested_days: int
    supported_days: int
    fetched_pkt: str
    mode: str
    source_label: str
    message: str
    current: dict[str, Any] = field(default_factory=dict)
    hourly_24h: pd.DataFrame = field(default_factory=pd.DataFrame)
    hourly_all: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class SmogForecastResult:
    """Alag Air Quality / Smog API result structure (sirf pollution/AQI data)."""

    city: str
    lat: float
    lon: float
    requested_days: int
    supported_days: int
    fetched_pkt: str
    mode: str
    source_label: str
    message: str
    current: dict[str, Any] = field(default_factory=dict)
    hourly_24h: pd.DataFrame = field(default_factory=pd.DataFrame)
    hourly_all: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)


_LOGGER_LOCK = threading.Lock()
_SCHEDULER_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_LOGGER_ENABLED = True


def set_background_logger_enabled(enabled: bool) -> None:
    """Live API polling toggle k mutabiq background 5-min logger ko enable/pause krta hai."""
    global _LOGGER_ENABLED
    _LOGGER_ENABLED = bool(enabled)


def _pick_current_row(df: pd.DataFrame) -> pd.Series | dict[str, Any]:
    """
    Hourly series (jis mn past aur future forecast dono ho sakte hain) sy
    current PKT time k mutabiq sab sy qareebi observation (timestamp <= now_pkt) select krta hai.
    """
    if df is None or df.empty:
        return {}
    if "timestamp" not in df.columns:
        return df.iloc[-1]
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    valid = df[ts.notna()].copy()
    if valid.empty:
        return df.iloc[-1]
    valid["_ts_tmp"] = ts[ts.notna()]
    now_naive = datetime.now(PKT_TZ).replace(tzinfo=None)
    past_or_now = valid[valid["_ts_tmp"] <= now_naive]
    if not past_or_now.empty:
        chosen = past_or_now.sort_values("_ts_tmp").iloc[-1]
    else:
        chosen = valid.sort_values("_ts_tmp").iloc[0]
    return chosen.drop(labels=["_ts_tmp"], errors="ignore")


def decode_wmo(code: Any) -> tuple[str, str]:
    """WMO weather code ko readable description aur icon mn convert krta hai."""
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return ("Unavailable", "🌡️")
    try:
        c_int = int(float(code))
    except (TypeError, ValueError):
        return ("Unavailable", "🌡️")
    return WMO_WEATHER_CODES.get(c_int, ("Variable Conditions", "⛅"))


def now_pkt_str(fmt: str = "%Y-%m-%d %H:%M:%S PKT") -> str:
    """Current time Asia/Karachi (PKT) mn return krta hai."""
    return datetime.now(PKT_TZ).strftime(fmt)


def _num(val: Any) -> float | None:
    """Safely float mn convert krta hai; NaN/inf/invalid pr None return krta hai (zero nahi)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _pm25_to_us_aqi_val(pm25: float | None) -> float | None:
    """US-EPA PM2.5 breakpoint formula (0-500)."""
    if pm25 is None or not math.isfinite(pm25) or pm25 < 0.0:
        return None
    c_val = round(float(pm25), 1)
    breakpoints: list[tuple[float, float, int, int]] = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= c_val <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (c_val - c_lo) + i_lo, 1)
    if c_val > 500.4:
        return 500.0
    if 12.0 < c_val < 12.1:
        return 50.5
    return None


def _aqi_category_label(aqi: float | None) -> str:
    if aqi is None or not math.isfinite(aqi):
        return "Data Unavailable"
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


_SENSOR_CACHE: dict[str, Any] = {"ts": 0.0, "sensors": []}


def fetch_pakistan_ground_sensors(timeout: float = 2.0) -> list[dict[str, Any]]:
    """
    Fetches live zero-key physical air-quality sensors in Pakistan from Sensor.Community.
    Gracefully returns an empty list if offline or no physical sensors report in Pakistan.
    """
    now_t = time.time()
    if now_t - float(_SENSOR_CACHE.get("ts", 0.0)) < 300.0:
        return list(_SENSOR_CACHE.get("sensors") or [])

    parsed: list[dict[str, Any]] = []
    try:
        resp = requests.get(SENSOR_COMMUNITY_PK_URL, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, list):
                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    loc = item.get("location") or {}
                    slat = _num(loc.get("latitude"))
                    slon = _num(loc.get("longitude"))
                    if slat is None or slon is None:
                        continue
                    pm25_v, pm10_v = None, None
                    for sv in item.get("sensordatavalues") or []:
                        if not isinstance(sv, dict):
                            continue
                        vt = str(sv.get("value_type") or "").upper()
                        if vt == "P2":
                            pm25_v = _num(sv.get("value"))
                        elif vt == "P1":
                            pm10_v = _num(sv.get("value"))
                    if pm25_v is None and pm10_v is None:
                        continue
                    parsed.append({
                        "sensor_id": str(item.get("sensor", {}).get("id") or loc.get("id") or "SC"),
                        "lat": slat,
                        "lon": slon,
                        "pm2_5": pm25_v,
                        "pm10": pm10_v,
                        "aqi": _pm25_to_us_aqi_val(pm25_v),
                        "timestamp": str(item.get("timestamp") or now_pkt_str("%Y-%m-%d %H:%M")),
                        "source": "Sensor.Community Ground Monitor",
                    })
    except Exception:
        parsed = []

    _SENSOR_CACHE["ts"] = now_t
    _SENSOR_CACHE["sensors"] = parsed
    return parsed


def fetch_waqi_station(lat: float, lon: float, token: str | None = None, timeout: float = 5.0) -> dict[str, Any] | None:
    """Fetches nearest physical WAQI / US Consulate / EPA monitor when a free WAQI token is set."""
    tok = (token or os.environ.get("WAQI_TOKEN") or "").strip()
    if not tok:
        return None
    try:
        resp = requests.get(
            WAQI_GEO_URL.format(lat=round(float(lat), 4), lon=round(float(lon), 4)),
            params={"token": tok},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        if not isinstance(payload, dict) or payload.get("status") != "ok":
            return None
        data = payload.get("data") or {}
        iaqi = data.get("iaqi") or {}
        aqi_v = _num(data.get("aqi"))
        pm25_iaqi = _num((iaqi.get("pm25") or {}).get("v"))
        pm10_iaqi = _num((iaqi.get("pm10") or {}).get("v"))
        city_info = data.get("city") or {}
        geo = city_info.get("geo") or [lat, lon]
        dist_km = _haversine_km(lat, lon, float(geo[0]), float(geo[1])) if len(geo) >= 2 else 0.0
        return {
            "station_name": str(city_info.get("name") or "WAQI Ground Station"),
            "aqi": aqi_v,
            "pm25_aqi": pm25_iaqi,
            "pm10_aqi": pm10_iaqi,
            "dist_km": round(dist_km, 1),
            "time": str((data.get("time") or {}).get("s") or now_pkt_str("%Y-%m-%d %H:%M")),
            "source": "WAQI Physical Ground Station",
        }
    except Exception:
        return None


SUGGESTED_PAKISTAN_CITIES: list[str] = [
    "Islamabad", "Lahore", "Karachi", "Rawalpindi", "Bahawalpur", "Multan",
    "Faisalabad", "Peshawar", "Quetta", "Sialkot", "Gujranwala", "Hyderabad",
    "Abbottabad", "Murree", "Swat", "Mingora", "Gilgit", "Skardu",
    "Muzaffarabad", "Mirpur (AJK)", "Rawalakot", "Bagh", "Chitral", "Hunza",
    "Chilas", "Khaplu", "Sargodha", "Sukkur", "Mardan", "Swabi", "Charsadda",
    "Dera Ghazi Khan", "Sahiwal", "Gujrat", "Rahim Yar Khan", "Jhang", "Okara",
    "Larkana", "Gwadar", "Nawabshah", "Turbat", "Kasur", "Sheikhupura",
    "Jhelum", "Chakwal", "Attock", "Kohat", "Bannu", "Mansehra", "Kotli",
    "Khuzdar", "Ziarat", "Zhob", "Chaman", "Sibi", "Bahawalnagar", "Dera Ismail Khan",
    "Mirpur Khas", "Thatta", "Badin", "Jacobabad", "Vehari", "Mianwali",
]


def _make_code(city: str) -> str:
    letters = re.sub(r"[^A-Za-z]", "", city).upper()
    return (letters[:3] if len(letters) >= 3 else letters.ljust(3, "X"))


def station_id_for(city: str, custom_info: dict[str, Any] | None = None) -> str:
    if custom_info and custom_info.get("id"):
        return str(custom_info["id"])
    if city in CITIES and CITIES[city].get("id"):
        return str(CITIES[city]["id"])
    return f"STN-{_make_code(city)}-001"


def nearest_supported_city(lat: float, lon: float) -> tuple[str, float]:
    """Haversine formula sy nearest supported city aur distance (km) nikalta hai."""
    best_city = "Bahawalpur"
    best_dist = float("inf")
    r_earth = 6371.0
    lat1, lon1 = math.radians(lat), math.radians(lon)
    for cname, info in CITIES.items():
        lat2 = math.radians(float(info["lat"]))
        lon2 = math.radians(float(info["lon"]))
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
        dist = 2.0 * r_earth * math.asin(math.sqrt(min(1.0, max(0.0, a))))
        if dist < best_dist:
            best_dist = dist
            best_city = cname
    return best_city, round(best_dist, 1)


def _match_supported_city_name(raw_city: str) -> str | None:
    low = (raw_city or "").strip().lower()
    if not low:
        return None
    for cname in CITIES.keys():
        if cname.lower() == low:
            return cname
    return None


def detect_ip_location(timeout: float = 4.0) -> dict[str, Any] | None:
    """Secondary fallback when browser GPS is unavailable/denied; never fabricates coordinates."""
    providers = [
        ("ipwho", IP_GEO_HTTPS_URL),
        ("ip-api", IP_GEO_URL),
        ("ipapi.co", IP_GEO_IPAPI_URL),
    ]
    for provider_name, url in providers:
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "EnviroCast/1.0"})
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                continue
            if provider_name == "ip-api" and data.get("status") != "success":
                continue
            if provider_name == "ipwho" and data.get("success") is False:
                continue
            if provider_name == "ipapi.co" and data.get("error"):
                continue

            lat = _num(data.get("lat") if provider_name == "ip-api" else data.get("latitude"))
            lon = _num(data.get("lon") if provider_name == "ip-api" else data.get("longitude"))
            ip_city = str(data.get("city") or "").strip()
            region = str(data.get("regionName") or data.get("region") or "").strip()

            exact_city = _match_supported_city_name(ip_city)
            if exact_city:
                res_lat = float(CITIES[exact_city]["lat"]) if lat is None else lat
                res_lon = float(CITIES[exact_city]["lon"]) if lon is None else lon
                logger.info(
                    "IP geolocation fallback (%s) matched city=%s raw_city=%r lat=%.4f lon=%.4f",
                    provider_name,
                    exact_city,
                    ip_city,
                    res_lat,
                    res_lon,
                )
                return {
                    "city": exact_city,
                    "detected_label": f"Fallback IP ({exact_city} via {provider_name})",
                    "lat": res_lat,
                    "lon": res_lon,
                    "distance_km": 0.0,
                    "method": "ip",
                    "provider": provider_name,
                    "raw_city": ip_city,
                    "region": region,
                }

            if lat is not None and lon is not None:
                nearest_city, dist_km = nearest_supported_city(lat, lon)
                logger.info(
                    "IP geolocation fallback (%s) raw_city=%r -> nearest=%s (~%.1f km, lat=%.4f lon=%.4f)",
                    provider_name,
                    ip_city,
                    nearest_city,
                    dist_km,
                    lat,
                    lon,
                )
                return {
                    "city": nearest_city,
                    "detected_label": f"Fallback IP ({ip_city or nearest_city}, ~{dist_km} km via {provider_name})",
                    "lat": lat,
                    "lon": lon,
                    "distance_km": dist_km,
                    "method": "ip",
                    "provider": provider_name,
                    "raw_city": ip_city,
                    "region": region,
                }
        except Exception as exc:
            logger.debug("IP geolocation provider %s failed: %s", provider_name, exc)
            continue
    logger.warning("All IP geolocation fallback providers failed or were unreachable.")
    return None


def autocomplete_cities(query: str, custom_cities: dict[str, dict[str, Any]] | None = None) -> list[str]:
    """Typing k sath instant city suggestions return krta hai."""
    q = (query or "").strip().lower()
    pool: list[str] = list(CITIES.keys())
    if custom_cities:
        for k in custom_cities.keys():
            if k not in pool:
                pool.append(k)
    if not q:
        return pool[:8]
    starts = [c for c in pool if c.lower().startswith(q)]
    contains = [c for c in pool if q in c.lower() and c not in starts]
    return (starts + contains)[:10]


def search_city_live(query: str, timeout: float = 6.0) -> dict[str, Any] | None:
    """Open-Meteo Geocoding API sy city coordinates search krta hai."""
    clean_q = (query or "").strip()
    if len(clean_q) < 2:
        return None
    try:
        resp = requests.get(
            GEOCODING_URL,
            params={"name": clean_q, "count": 5, "language": "en", "format": "json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") if isinstance(payload, dict) else None
        if not results:
            return None
        pk_matches = [r for r in results if str(r.get("country_code", "")).upper() == "PK"]
        best = pk_matches[0] if pk_matches else results[0]
        name = str(best.get("name") or clean_q).title()
        region = str(best.get("admin1") or best.get("country") or "Pakistan").strip()
        lat = _num(best.get("latitude"))
        lon = _num(best.get("longitude"))
        if lat is None or lon is None:
            return None
        return {
            "name": name,
            "label": f"{name} ({region})",
            "lat": lat,
            "lon": lon,
            "id": f"PK-{_make_code(name)}-GEO",
            "province": region,
        }
    except Exception:
        return None


@contextmanager
def _db_connect():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """SQLite tables aur index initialize krta hai (existing data ko mehfooz rakhte hue)."""
    ddl = """
    CREATE TABLE IF NOT EXISTS logged_observations (
        record_id TEXT PRIMARY KEY,
        timestamp_utc TEXT NOT NULL,
        timestamp_pkt TEXT NOT NULL,
        city_id TEXT NOT NULL,
        city_name TEXT NOT NULL,
        province TEXT,
        latitude REAL,
        longitude REAL,
        location_type TEXT,
        aqi REAL,
        pm25 REAL,
        pm10 REAL,
        dust REAL,
        temperature REAL,
        apparent_temperature REAL,
        humidity REAL,
        wind_speed REAL,
        wind_direction REAL,
        precipitation REAL,
        pressure REAL,
        cloud_cover REAL,
        uv_index REAL,
        data_source TEXT NOT NULL,
        source_timestamp TEXT NOT NULL,
        data_status TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS historical_uploads (
        upload_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_name TEXT NOT NULL,
        station_id TEXT NOT NULL,
        city_name TEXT,
        timestamp_pkt TEXT NOT NULL,
        pm25 REAL,
        pm10 REAL,
        dust REAL,
        wind_speed REAL,
        temperature REAL,
        humidity REAL,
        quality_flag TEXT NOT NULL,
        uploaded_at_pkt TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_obs_city_pkt ON logged_observations(city_name, timestamp_pkt);
    """
    with _db_connect() as conn:
        conn.executescript(ddl)
        existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(logged_observations)").fetchall()}
        expected_extra = {
            "province": "TEXT",
            "apparent_temperature": "REAL",
            "cloud_cover": "REAL",
            "uv_index": "REAL",
        }
        for col_name, col_type in expected_extra.items():
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE logged_observations ADD COLUMN {col_name} {col_type};")
        conn.commit()


def save_uploaded_records(batch_name: str, clean_df: pd.DataFrame) -> int:
    """Cleaned uploaded station CSV rows ko SQLite `historical_uploads` table mn save krta hai."""
    if clean_df is None or clean_df.empty:
        return 0
    init_db()
    uploaded_at = now_pkt_str()
    rows: list[tuple[Any, ...]] = []
    for _, r in clean_df.iterrows():
        stuck = bool(r.get("stuck_sensor_flag", False))
        outlier = bool(r.get("iqr_outlier_flag", False))
        flags = []
        if stuck:
            flags.append("STUCK_SENSOR")
        if outlier:
            flags.append("IQR_OUTLIER")
        q_flag = ",".join(flags) if flags else "CLEAN"

        ts_val = r.get("timestamp_pkt") or r.get("timestamp") or ""
        rows.append((
            str(batch_name),
            str(r.get("station_id") or "UNKNOWN"),
            str(r.get("city") or ""),
            str(ts_val),
            _num(r.get("pm2_5")),
            _num(r.get("pm10")),
            _num(r.get("dust")),
            _num(r.get("wind_speed")),
            _num(r.get("temperature")),
            _num(r.get("humidity")),
            q_flag,
            uploaded_at,
        ))
    if not rows:
        return 0
    with _db_connect() as conn:
        conn.executemany(
            """
            INSERT INTO historical_uploads (
                batch_name, station_id, city_name, timestamp_pkt,
                pm25, pm10, dust, wind_speed, temperature, humidity,
                quality_flag, uploaded_at_pkt
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def load_uploaded_records(limit: int = 200) -> pd.DataFrame:
    """SQLite `historical_uploads` sy saved station upload records load krta hai."""
    init_db()
    try:
        with _db_connect() as conn:
            return pd.read_sql_query(
                "SELECT upload_id, batch_name, station_id, city_name, timestamp_pkt, pm25, pm10, dust, wind_speed, temperature, humidity, quality_flag, uploaded_at_pkt FROM historical_uploads ORDER BY upload_id DESC LIMIT ?",
                conn,
                params=(max(1, int(limit)),),
            )
    except Exception:
        return pd.DataFrame()


def _weather_cache_key(city: str, days: int) -> str:
    return f"weather::{city.strip().lower()}::{int(days)}"


def _smog_cache_key(city: str, days: int) -> str:
    return f"smog::{city.strip().lower()}::{int(days)}"


def _read_cache_store() -> dict[str, Any]:
    try:
        if not CACHE_JSON.exists():
            return {}
        with open(CACHE_JSON, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _write_cache_store(store: dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = CACHE_JSON.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(store, fh, indent=2, default=str)
        os.replace(tmp_path, CACHE_JSON)
    except Exception as exc:
        logger.warning("Failed to save cache store: %s", exc)


def save_weather_cache(result: WeatherForecastResult) -> None:
    """Weather API data ko alag cache key mn save krta hai."""
    with _CACHE_LOCK:
        store = _read_cache_store()
        key = _weather_cache_key(result.city, result.requested_days)
        h24_df = result.hourly_24h
        hall_df = result.hourly_all
        d_df = result.daily
        store[key] = {
            "city": result.city,
            "lat": result.lat,
            "lon": result.lon,
            "requested_days": result.requested_days,
            "supported_days": result.supported_days,
            "fetched_pkt": result.fetched_pkt,
            "source_label": result.source_label,
            "current": result.current,
            "hourly_24h": h24_df.where(pd.notna(h24_df), None).to_dict(orient="records") if not h24_df.empty else [],
            "hourly_all": hall_df.where(pd.notna(hall_df), None).to_dict(orient="records") if not hall_df.empty else [],
            "daily": d_df.where(pd.notna(d_df), None).to_dict(orient="records") if not d_df.empty else [],
        }
        _write_cache_store(store)


def load_weather_cache(city: str, days: int = 7) -> WeatherForecastResult | None:
    """Saved weather cache read krta hai (agar available ho)."""
    store = _read_cache_store()
    entry = store.get(_weather_cache_key(city, days))
    if not isinstance(entry, dict):
        return None
    h24 = pd.DataFrame(entry.get("hourly_24h") or [])
    hall = pd.DataFrame(entry.get("hourly_all") or [])
    daily = pd.DataFrame(entry.get("daily") or [])
    if h24.empty and daily.empty:
        return None
    fetched = str(entry.get("fetched_pkt") or "Unknown")
    return WeatherForecastResult(
        city=str(entry.get("city") or city),
        lat=float(entry.get("lat") or 0.0),
        lon=float(entry.get("lon") or 0.0),
        requested_days=int(entry.get("requested_days") or days),
        supported_days=int(entry.get("supported_days") or len(daily)),
        fetched_pkt=fetched,
        mode="cached",
        source_label=f"Cached Weather ({fetched})",
        message=f"Cached weather data shown (fetched at {fetched}).",
        current=dict(entry.get("current") or {}),
        hourly_24h=h24,
        hourly_all=hall,
        daily=daily,
    )


def save_smog_cache(result: SmogForecastResult) -> None:
    """Air Quality / Smog API data ko alag cache key mn save krta hai."""
    with _CACHE_LOCK:
        store = _read_cache_store()
        key = _smog_cache_key(result.city, result.requested_days)
        h24_df = result.hourly_24h
        hall_df = result.hourly_all
        d_df = result.daily
        store[key] = {
            "city": result.city,
            "lat": result.lat,
            "lon": result.lon,
            "requested_days": result.requested_days,
            "supported_days": result.supported_days,
            "fetched_pkt": result.fetched_pkt,
            "source_label": result.source_label,
            "current": result.current,
            "hourly_24h": h24_df.where(pd.notna(h24_df), None).to_dict(orient="records") if not h24_df.empty else [],
            "hourly_all": hall_df.where(pd.notna(hall_df), None).to_dict(orient="records") if not hall_df.empty else [],
            "daily": d_df.where(pd.notna(d_df), None).to_dict(orient="records") if not d_df.empty else [],
        }
        _write_cache_store(store)


def load_smog_cache(city: str, days: int = 7) -> SmogForecastResult | None:
    """Saved smog/air-quality cache read krta hai (agar available ho)."""
    store = _read_cache_store()
    entry = store.get(_smog_cache_key(city, days))
    if not isinstance(entry, dict):
        return None
    h24 = pd.DataFrame(entry.get("hourly_24h") or [])
    hall = pd.DataFrame(entry.get("hourly_all") or [])
    daily = pd.DataFrame(entry.get("daily") or [])
    if h24.empty and daily.empty:
        return None
    fetched = str(entry.get("fetched_pkt") or "Unknown")
    return SmogForecastResult(
        city=str(entry.get("city") or city),
        lat=float(entry.get("lat") or 0.0),
        lon=float(entry.get("lon") or 0.0),
        requested_days=int(entry.get("requested_days") or days),
        supported_days=int(entry.get("supported_days") or len(daily)),
        fetched_pkt=fetched,
        mode="cached",
        source_label=f"Cached Air Quality ({fetched})",
        message=f"Cached air-quality data shown (fetched at {fetched}).",
        current=dict(entry.get("current") or {}),
        hourly_24h=h24,
        hourly_all=hall,
        daily=daily,
    )


def fetch_weather_forecast(
    city: str,
    lat: float,
    lon: float,
    forecast_days: int = 7,
    use_live: bool = True,
    timeout: float = 10.0,
) -> WeatherForecastResult:
    """
    Alag Open-Meteo Weather API client:
    Current weather, 24-hour hourly forecast, aur 7-day / up to 15-day daily forecast.
    Missing values ko zero nahi banata; sirf API sy aaya real data use krta hai.
    """
    fetched = now_pkt_str()
    req_days = max(1, min(15, int(forecast_days)))

    if not use_live:
        cached = load_weather_cache(city, req_days)
        if cached is not None:
            return cached
        return WeatherForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=0,
            fetched_pkt=fetched,
            mode="unavailable",
            source_label="Weather API Disabled",
            message="Live weather polling is off and no cached weather data is available.",
        )

    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Karachi",
        "forecast_days": req_days,
        "past_days": 1,
        "current": (
            "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
            "precipitation,cloud_cover,visibility,uv_index,weather_code"
        ),
        "hourly": (
            "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
            "precipitation_probability,precipitation,cloud_cover,visibility,uv_index,weather_code"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,precipitation_sum,wind_speed_10m_max,sunrise,sunset"
        ),
    }

    try:
        resp = requests.get(WEATHER_URL, params=params, timeout=timeout)
        if resp.status_code == 429:
            raise RuntimeError("Open-Meteo Weather API rate limit (HTTP 429)")
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "hourly" not in payload or "daily" not in payload:
            raise ValueError("Invalid Weather API JSON structure")

        raw_curr = payload.get("current") if isinstance(payload.get("current"), dict) else {}
        hourly_df = pd.DataFrame(payload.get("hourly") or {})
        daily_df = pd.DataFrame(payload.get("daily") or {})

        if hourly_df.empty or "time" not in hourly_df.columns:
            raise ValueError("Weather hourly data missing")

        hourly_df["time_pkt"] = pd.to_datetime(hourly_df["time"], errors="coerce")
        hourly_df = hourly_df.dropna(subset=["time_pkt"]).sort_values("time_pkt").reset_index(drop=True)

        now_naive = datetime.now(PKT_TZ).replace(tzinfo=None)
        upcoming = hourly_df[hourly_df["time_pkt"] >= now_naive].head(24)
        hourly_24h = (upcoming if not upcoming.empty else hourly_df.tail(24)).copy()
        hourly_24h["time_label"] = hourly_24h["time_pkt"].dt.strftime("%Y-%m-%d %H:%M")

        if not daily_df.empty and "time" in daily_df.columns:
            daily_df["date_dt"] = pd.to_datetime(daily_df["time"], errors="coerce")
            daily_df = daily_df.dropna(subset=["date_dt"]).sort_values("date_dt").reset_index(drop=True)
            # Sirf aaj ya aane wale din rakhein taake fake din na banein
            today_floor = pd.Timestamp(now_naive.date())
            future_daily = daily_df[daily_df["date_dt"] >= today_floor].head(req_days).copy()
            if not future_daily.empty:
                daily_df = future_daily
            else:
                daily_df = daily_df.head(req_days).copy()
            daily_df["day_name"] = daily_df["date_dt"].dt.strftime("%a")
            daily_df["date_label"] = daily_df["date_dt"].dt.strftime("%Y-%m-%d")

        # Hourly humidity average per day (agar available ho) taake daily card mn dikhaya ja sake
        if not daily_df.empty and "relative_humidity_2m" in hourly_df.columns:
            h_tmp = hourly_df.copy()
            h_tmp["date_label"] = h_tmp["time_pkt"].dt.strftime("%Y-%m-%d")
            hum_map = h_tmp.groupby("date_label")["relative_humidity_2m"].mean().to_dict()
            daily_df["humidity_mean"] = daily_df["date_label"].map(hum_map)

        ref_h = hourly_24h.iloc[0] if not hourly_24h.empty else {}
        w_code = raw_curr.get("weather_code") if raw_curr.get("weather_code") is not None else ref_h.get("weather_code")
        w_desc, w_icon = decode_wmo(w_code)

        current_weather = {
            "time": str(raw_curr.get("time") or ref_h.get("time") or ""),
            "temperature_c": _num(raw_curr.get("temperature_2m")) if _num(raw_curr.get("temperature_2m")) is not None else _num(ref_h.get("temperature_2m")),
            "feels_like_c": _num(raw_curr.get("apparent_temperature")) if _num(raw_curr.get("apparent_temperature")) is not None else _num(ref_h.get("apparent_temperature")),
            "humidity_pct": _num(raw_curr.get("relative_humidity_2m")) if _num(raw_curr.get("relative_humidity_2m")) is not None else _num(ref_h.get("relative_humidity_2m")),
            "wind_speed_kmh": _num(raw_curr.get("wind_speed_10m")) if _num(raw_curr.get("wind_speed_10m")) is not None else _num(ref_h.get("wind_speed_10m")),
            "wind_direction_deg": _num(raw_curr.get("wind_direction_10m")) if _num(raw_curr.get("wind_direction_10m")) is not None else _num(ref_h.get("wind_direction_10m")),
            "wind_gusts_kmh": _num(raw_curr.get("wind_gusts_10m")) if _num(raw_curr.get("wind_gusts_10m")) is not None else _num(ref_h.get("wind_gusts_10m")),
            "precipitation_mm": _num(raw_curr.get("precipitation")) if _num(raw_curr.get("precipitation")) is not None else _num(ref_h.get("precipitation")),
            "cloud_cover_pct": _num(raw_curr.get("cloud_cover")) if _num(raw_curr.get("cloud_cover")) is not None else _num(ref_h.get("cloud_cover")),
            "visibility_m": _num(raw_curr.get("visibility")) if _num(raw_curr.get("visibility")) is not None else _num(ref_h.get("visibility")),
            "uv_index": _num(raw_curr.get("uv_index")) if _num(raw_curr.get("uv_index")) is not None else _num(ref_h.get("uv_index")),
            "weather_code": w_code,
            "condition": w_desc,
            "icon": w_icon,
            "sunrise": str(daily_df.iloc[0]["sunrise"]) if (not daily_df.empty and "sunrise" in daily_df.columns) else "N/A",
            "sunset": str(daily_df.iloc[0]["sunset"]) if (not daily_df.empty and "sunset" in daily_df.columns) else "N/A",
        }

        supported_days = int(len(daily_df))
        res = WeatherForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=supported_days,
            fetched_pkt=fetched,
            mode="live",
            source_label="Open-Meteo Weather API (PKT)",
            message=f"Live weather data fetched ({supported_days} forecast days available).",
            current=current_weather,
            hourly_24h=hourly_24h.reset_index(drop=True),
            hourly_all=hourly_df,
            daily=daily_df.reset_index(drop=True),
        )
        save_weather_cache(res)
        return res

    except Exception as exc:
        err_msg = str(exc)
        cached = load_weather_cache(city, req_days)
        if cached is not None:
            cached.message = f"Weather API unavailable ({err_msg}); cached weather shown."
            return cached
        return WeatherForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=0,
            fetched_pkt=fetched,
            mode="unavailable",
            source_label="Open-Meteo Weather API",
            message=f"Forecast Unavailable ({err_msg})",
        )


def fetch_smog_forecast(
    city: str,
    lat: float,
    lon: float,
    forecast_days: int = 7,
    use_live: bool = True,
    timeout: float = 10.0,
) -> SmogForecastResult:
    """
    Alag Open-Meteo Air Quality API client:
    Current AQI/PM2.5/PM10/Dust, 24-hour hourly pollution forecast, aur 7-day daily smog forecast.
    Weather variables mix nahi krta aur missing values ko zero nahi banata.
    """
    fetched = now_pkt_str()
    req_days = max(1, min(14, int(forecast_days)))

    if not use_live:
        cached = load_smog_cache(city, req_days)
        if cached is not None:
            return cached
        return SmogForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=0,
            fetched_pkt=fetched,
            mode="unavailable",
            source_label="Air Quality API Disabled",
            message="Live air-quality polling is off and no cached smog data is available.",
        )

    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Karachi",
        "forecast_days": req_days,
        "past_days": 1,
        "current": "pm10,pm2_5,dust,us_aqi,european_aqi,nitrogen_dioxide,ozone,sulphur_dioxide,carbon_monoxide",
        "hourly": "pm2_5,pm10,dust,us_aqi,european_aqi,nitrogen_dioxide,ozone,sulphur_dioxide,carbon_monoxide",
    }

    try:
        resp = requests.get(AIR_QUALITY_URL, params=params, timeout=timeout)
        if resp.status_code == 429:
            raise RuntimeError("Open-Meteo Air Quality API rate limit (HTTP 429)")
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "hourly" not in payload:
            raise ValueError("Invalid Air Quality API JSON structure")

        raw_curr = payload.get("current") if isinstance(payload.get("current"), dict) else {}
        hourly_df = pd.DataFrame(payload.get("hourly") or {})
        if hourly_df.empty or "time" not in hourly_df.columns:
            raise ValueError("Air Quality hourly data missing")

        hourly_df["time_pkt"] = pd.to_datetime(hourly_df["time"], errors="coerce")
        hourly_df = hourly_df.dropna(subset=["time_pkt"]).sort_values("time_pkt").reset_index(drop=True)

        now_naive = datetime.now(PKT_TZ).replace(tzinfo=None)
        upcoming = hourly_df[hourly_df["time_pkt"] >= now_naive].head(24)
        hourly_24h = (upcoming if not upcoming.empty else hourly_df.tail(24)).copy()
        hourly_24h["time_label"] = hourly_24h["time_pkt"].dt.strftime("%Y-%m-%d %H:%M")

        today_floor = pd.Timestamp(now_naive.date())
        fut_df = hourly_df[hourly_df["time_pkt"] >= today_floor].copy()
        daily_records: list[dict[str, Any]] = []
        if not fut_df.empty:
            fut_df["day_dt"] = fut_df["time_pkt"].dt.floor("D")
            for day_dt, grp in fut_df.groupby("day_dt"):
                if len(daily_records) >= req_days:
                    break
                pm25_vals = pd.to_numeric(grp["pm2_5"], errors="coerce").dropna() if "pm2_5" in grp else pd.Series(dtype=float)
                pm10_vals = pd.to_numeric(grp["pm10"], errors="coerce").dropna() if "pm10" in grp else pd.Series(dtype=float)
                dust_vals = pd.to_numeric(grp["dust"], errors="coerce").dropna() if "dust" in grp else pd.Series(dtype=float)
                aqi_vals = pd.to_numeric(grp["us_aqi"], errors="coerce").dropna() if "us_aqi" in grp else pd.Series(dtype=float)
                eu_vals = pd.to_numeric(grp["european_aqi"], errors="coerce").dropna() if "european_aqi" in grp else pd.Series(dtype=float)

                # Agar us din mn koi valid pollution reading hi nahi hai to fake day na banayein
                if pm25_vals.empty and pm10_vals.empty and aqi_vals.empty:
                    continue

                daily_records.append({
                    "date_dt": day_dt,
                    "day_name": pd.Timestamp(day_dt).strftime("%a"),
                    "date_label": pd.Timestamp(day_dt).strftime("%Y-%m-%d"),
                    "us_aqi": round(float(aqi_vals.mean()), 1) if not aqi_vals.empty else None,
                    "us_aqi_max": round(float(aqi_vals.max()), 1) if not aqi_vals.empty else None,
                    "pm25_us_aqi": _pm25_to_us_aqi_val(float(pm25_vals.mean())) if not pm25_vals.empty else None,
                    "european_aqi": round(float(eu_vals.mean()), 1) if not eu_vals.empty else None,
                    "pm2_5": round(float(pm25_vals.mean()), 2) if not pm25_vals.empty else None,
                    "pm10": round(float(pm10_vals.mean()), 2) if not pm10_vals.empty else None,
                    "dust": round(float(dust_vals.mean()), 2) if not dust_vals.empty else None,
                    "valid_hours": int(len(pm25_vals)),
                })

        daily_df = pd.DataFrame(daily_records)
        ref_h = hourly_24h.iloc[0] if not hourly_24h.empty else {}

        c_pm25 = _num(raw_curr.get("pm2_5")) if _num(raw_curr.get("pm2_5")) is not None else _num(ref_h.get("pm2_5"))
        c_pm10 = _num(raw_curr.get("pm10")) if _num(raw_curr.get("pm10")) is not None else _num(ref_h.get("pm10"))
        c_dust = _num(raw_curr.get("dust")) if _num(raw_curr.get("dust")) is not None else _num(ref_h.get("dust"))
        c_aqi = _num(raw_curr.get("us_aqi")) if _num(raw_curr.get("us_aqi")) is not None else _num(ref_h.get("us_aqi"))
        c_eu = _num(raw_curr.get("european_aqi")) if _num(raw_curr.get("european_aqi")) is not None else _num(ref_h.get("european_aqi"))
        c_no2 = _num(raw_curr.get("nitrogen_dioxide")) if _num(raw_curr.get("nitrogen_dioxide")) is not None else _num(ref_h.get("nitrogen_dioxide"))
        c_o3 = _num(raw_curr.get("ozone")) if _num(raw_curr.get("ozone")) is not None else _num(ref_h.get("ozone"))
        c_so2 = _num(raw_curr.get("sulphur_dioxide")) if _num(raw_curr.get("sulphur_dioxide")) is not None else _num(ref_h.get("sulphur_dioxide"))
        c_co = _num(raw_curr.get("carbon_monoxide")) if _num(raw_curr.get("carbon_monoxide")) is not None else _num(ref_h.get("carbon_monoxide"))

        # Check physical ground sensors near this coordinate (Sensor.Community + optional WAQI token)
        ground_note = ""
        ground_pm25 = None
        ground_aqi = None
        ground_station = None
        try:
            pk_sensors = fetch_pakistan_ground_sensors(timeout=min(timeout, 4.0))
            nearby = [
                (s, _haversine_km(lat, lon, float(s["lat"]), float(s["lon"])))
                for s in pk_sensors
                if _haversine_km(lat, lon, float(s["lat"]), float(s["lon"])) <= 25.0
            ]
            if nearby:
                best_s, best_d = min(nearby, key=lambda x: x[1])
                ground_pm25 = best_s.get("pm2_5")
                ground_aqi = best_s.get("aqi")
                ground_station = f"Sensor.Community #{best_s.get('sensor_id')} (~{best_d:.1f} km)"
                ground_note = f"Physical sensor detected: {ground_station}"
        except Exception:
            pass

        current_smog = {
            "source_timestamp": str(raw_curr.get("time") or ref_h.get("time") or "N/A"),
            "us_aqi": c_aqi,
            "pm25_us_aqi": _pm25_to_us_aqi_val(c_pm25),
            "european_aqi": c_eu,
            "pm2_5": c_pm25,
            "pm10": c_pm10,
            "dust": c_dust,
            "nitrogen_dioxide": c_no2,
            "ozone": c_o3,
            "sulphur_dioxide": c_so2,
            "carbon_monoxide": c_co,
            "ground_station_pm25": ground_pm25,
            "ground_station_aqi": ground_aqi,
            "ground_station_name": ground_station,
            "ground_note": ground_note,
        }

        supported_days = int(len(daily_df))
        res = SmogForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=supported_days,
            fetched_pkt=fetched,
            mode="live",
            source_label="Open-Meteo Air Quality API (PKT)",
            message=f"Live air-quality data fetched ({supported_days} smog forecast days available).",
            current=current_smog,
            hourly_24h=hourly_24h.reset_index(drop=True),
            hourly_all=hourly_df,
            daily=daily_df,
        )
        save_smog_cache(res)
        return res

    except Exception as exc:
        err_msg = str(exc)
        cached = load_smog_cache(city, req_days)
        if cached is not None:
            cached.message = f"Air Quality API unavailable ({err_msg}); cached smog data shown."
            return cached
        return SmogForecastResult(
            city=city,
            lat=lat,
            lon=lon,
            requested_days=req_days,
            supported_days=0,
            fetched_pkt=fetched,
            mode="unavailable",
            source_label="Open-Meteo Air Quality API",
            message=f"Forecast Unavailable ({err_msg})",
        )


def fetch_live(
    city: str,
    custom_coords: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str, str]:
    """Existing compatibility helper: live AQ + Weather fetch kr k clean DataFrame return krta hai."""
    if custom_coords and _num(custom_coords.get("lat")) is not None and _num(custom_coords.get("lon")) is not None:
        lat = float(custom_coords["lat"])
        lon = float(custom_coords["lon"])
    elif city in CITIES:
        lat = float(CITIES[city]["lat"])
        lon = float(CITIES[city]["lon"])
    else:
        geo = search_city_live(city, timeout=min(timeout, 6.0))
        if not geo:
            raise ValueError(f"Coordinates could not be found for city '{city}'.")
        lat = float(geo["lat"])
        lon = float(geo["lon"])

    aq_params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Karachi",
        "past_days": 3,
        "forecast_days": 7,
        "hourly": "pm2_5,pm10,dust,us_aqi,european_aqi",
    }
    wx_params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Karachi",
        "past_days": 3,
        "forecast_days": 7,
        "hourly": (
            "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
            "surface_pressure,cloud_cover,precipitation,rain,snowfall,visibility,uv_index,weather_code"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,wind_speed_10m_max,uv_index_max,sunrise,sunset"
        ),
    }

    aq_resp = requests.get(AIR_QUALITY_URL, params=aq_params, timeout=timeout)
    aq_resp.raise_for_status()
    aq_json = aq_resp.json()

    wx_resp = requests.get(WEATHER_URL, params=wx_params, timeout=timeout)
    wx_resp.raise_for_status()
    wx_json = wx_resp.json()

    if not isinstance(aq_json, dict) or "hourly" not in aq_json:
        raise ValueError("Incomplete hourly payload returned by Open-Meteo AQ API.")
    if not isinstance(wx_json, dict) or "hourly" not in wx_json:
        raise ValueError("Incomplete hourly payload returned by Open-Meteo Weather API.")

    aq_df = pd.DataFrame(aq_json["hourly"])
    wx_df = pd.DataFrame(wx_json["hourly"])
    if "time" not in aq_df.columns or "time" not in wx_df.columns:
        raise ValueError("Missing 'time' column in Open-Meteo response.")

    merged = pd.merge(aq_df, wx_df, on="time", how="inner")
    if merged.empty:
        raise ValueError("No overlapping PKT hourly timestamps between AQ and Weather APIs.")

    rename_map = {
        "time": "timestamp",
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_direction",
        "wind_gusts_10m": "wind_gusts",
    }
    merged = merged.rename(columns=rename_map)
    merged["station_id"] = station_id_for(city, custom_coords)
    merged["city"] = city
    merged["data_origin"] = "Open-Meteo Model Estimate"

    for col in FRAME_COLUMNS:
        if col not in merged.columns:
            merged[col] = np.nan

    merged = merged[FRAME_COLUMNS].copy()
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
    merged = merged.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    pm25_valid = pd.to_numeric(merged["pm2_5"], errors="coerce").dropna()
    if pm25_valid.empty:
        raise ValueError("All PM2.5 values are null; preserving existing valid cache.")

    daily_wx = pd.DataFrame(wx_json.get("daily") or {})
    curr_row = _pick_current_row(merged)
    curr_ts = curr_row.get("timestamp")
    src_ts = str(pd.Timestamp(curr_ts).strftime("%Y-%m-%d %H:%M")) if pd.notna(curr_ts) else now_pkt_str("%Y-%m-%d %H:%M")

    current_snap: dict[str, Any] = {
        "timestamp": src_ts,
        "pm2_5": _num(curr_row.get("pm2_5")),
        "pm10": _num(curr_row.get("pm10")),
        "dust": _num(curr_row.get("dust")),
        "us_aqi": _num(curr_row.get("us_aqi")),
        "european_aqi": _num(curr_row.get("european_aqi")),
        "temperature": _num(curr_row.get("temperature")),
        "humidity": _num(curr_row.get("humidity")),
        "wind_speed": _num(curr_row.get("wind_speed")),
        "weather_code": curr_row.get("weather_code"),
        "lat": lat,
        "lon": lon,
    }
    return merged, daily_wx, current_snap, "Open-Meteo Model Estimate", src_ts


def fetch_historical_window(
    city: str,
    lat: float,
    lon: float,
    past_days: int = 7,
    use_live: bool = True,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """
    Overview timeframe bar (5 Days, 1 Week, 1 Month) k liye real historical hourly series fetch/cache krta hai.
    """
    p_days = max(1, min(31, int(past_days)))
    cache_key = f"history::{city.strip().lower()}::{p_days}"

    def _load_hist_cache() -> pd.DataFrame:
        store = _read_cache_store()
        entry = store.get(cache_key)
        if not isinstance(entry, dict) or not entry.get("records"):
            return pd.DataFrame()
        df_c = pd.DataFrame(entry["records"])
        if "timestamp" in df_c.columns:
            df_c["timestamp"] = pd.to_datetime(df_c["timestamp"], errors="coerce")
            df_c = df_c.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        return df_c

    if not use_live:
        return _load_hist_cache()

    try:
        aq_r = requests.get(
            AIR_QUALITY_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "timezone": "Asia/Karachi",
                "past_days": p_days,
                "forecast_days": 1,
                "hourly": "pm2_5,pm10,dust,us_aqi,european_aqi",
            },
            timeout=timeout,
        )
        aq_r.raise_for_status()
        wx_r = requests.get(
            WEATHER_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "timezone": "Asia/Karachi",
                "past_days": p_days,
                "forecast_days": 1,
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=timeout,
        )
        wx_r.raise_for_status()
        aq_df = pd.DataFrame((aq_r.json() or {}).get("hourly") or {})
        wx_df = pd.DataFrame((wx_r.json() or {}).get("hourly") or {})
        if aq_df.empty or wx_df.empty or "time" not in aq_df.columns or "time" not in wx_df.columns:
            return _load_hist_cache()
        merged = pd.merge(aq_df, wx_df, on="time", how="inner").rename(
            columns={
                "time": "timestamp",
                "temperature_2m": "temperature",
                "relative_humidity_2m": "humidity",
                "wind_speed_10m": "wind_speed",
            }
        )
        merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
        merged = merged.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if not merged.empty:
            with _CACHE_LOCK:
                store = _read_cache_store()
                save_df = merged.copy()
                save_df["timestamp"] = save_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
                store[cache_key] = {
                    "fetched_pkt": now_pkt_str(),
                    "records": save_df.where(pd.notna(save_df), None).to_dict(orient="records"),
                }
                _write_cache_store(store)
        return merged
    except Exception:
        return _load_hist_cache()


def _save_multi_city_cache(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    with _CACHE_LOCK:
        store = _read_cache_store()
        store["multi_city_snapshot"] = {
            "fetched_pkt": now_pkt_str(),
            "records": df.where(pd.notna(df), None).to_dict(orient="records"),
        }
        _write_cache_store(store)


def load_multi_city_cache(cities: list[str] | None = None) -> pd.DataFrame:
    store = _read_cache_store()
    entry = store.get("multi_city_snapshot")
    if not isinstance(entry, dict) or not entry.get("records"):
        return pd.DataFrame()
    out = pd.DataFrame(entry["records"])
    if cities and "City" in out.columns:
        out = out[out["City"].isin(cities)].reset_index(drop=True)
    return out


def fetch_multi_city_snapshot(
    cities: list[str] | None = None,
    timeout: float = 10.0,
    use_live: bool = True,
) -> pd.DataFrame:
    """Fetches real current AQ + weather snapshots across Pakistani cities in chunks (with cache fallback)."""
    target_cities = cities or [c for c, meta in CITIES.items() if meta.get("tier") != "area"]
    valid_cities = [c for c in target_cities if c in CITIES]
    if not valid_cities:
        return pd.DataFrame()

    if not use_live:
        return load_multi_city_cache(valid_cities)

    aq_all: list[dict[str, Any]] = []
    wx_all: list[dict[str, Any]] = []
    chunk_size = 25
    batches = [valid_cities[start:start + chunk_size] for start in range(0, len(valid_cities), chunk_size)]

    def _fetch_batch(batch_cities: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        lats = ",".join(str(CITIES[c]["lat"]) for c in batch_cities)
        lons = ",".join(str(CITIES[c]["lon"]) for c in batch_cities)
        aq_r = requests.get(
            AIR_QUALITY_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "timezone": "Asia/Karachi",
                "current": "pm2_5,pm10,dust,us_aqi",
            },
            timeout=timeout,
        )
        aq_r.raise_for_status()
        aq_data = aq_r.json()
        aq_items = aq_data if isinstance(aq_data, list) else [aq_data]

        wx_r = requests.get(
            WEATHER_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "timezone": "Asia/Karachi",
                "current": "temperature_2m,wind_speed_10m,weather_code",
            },
            timeout=timeout,
        )
        wx_r.raise_for_status()
        wx_data = wx_r.json()
        wx_items = wx_data if isinstance(wx_data, list) else [wx_data]
        return aq_items, wx_items

    try:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as pool:
            results = list(pool.map(_fetch_batch, batches))
        for aq_items, wx_items in results:
            aq_all.extend(aq_items)
            wx_all.extend(wx_items)
    except Exception:
        cached = load_multi_city_cache(valid_cities)
        if not cached.empty:
            return cached
        raise

    pk_sensors: list[dict[str, Any]] = []
    try:
        pk_sensors = fetch_pakistan_ground_sensors(timeout=min(timeout, 1.8))
    except Exception:
        pk_sensors = []

    rows: list[dict[str, Any]] = []
    for idx, cname in enumerate(valid_cities):
        cinfo = CITIES[cname]
        clat, clon = float(cinfo["lat"]), float(cinfo["lon"])
        a_item = aq_all[idx].get("current", {}) if idx < len(aq_all) and isinstance(aq_all[idx], dict) else {}
        w_item = wx_all[idx].get("current", {}) if idx < len(wx_all) and isinstance(wx_all[idx], dict) else {}

        pm25_v = _num(a_item.get("pm2_5"))
        pm10_v = _num(a_item.get("pm10"))
        model_aqi_v = _num(a_item.get("us_aqi"))
        wind_v = _num(w_item.get("wind_speed_10m"))
        temp_v = _num(w_item.get("temperature_2m"))
        upd_time = str(a_item.get("time") or w_item.get("time") or now_pkt_str("%Y-%m-%d %H:%M"))

        source_lbl = "Open-Meteo CAMS (PM2.5 US-EPA)"
        # Overlay verified physical ground sensor within 15 km if active
        nearby = [
            (s, _haversine_km(clat, clon, float(s["lat"]), float(s["lon"])))
            for s in pk_sensors
            if _haversine_km(clat, clon, float(s["lat"]), float(s["lon"])) <= 15.0 and s.get("pm2_5") is not None
        ]
        if nearby:
            best_s, _ = min(nearby, key=lambda x: x[1])
            if best_s.get("pm2_5") is not None:
                pm25_v = float(best_s["pm2_5"])
                source_lbl = f"Sensor.Community #{best_s.get('sensor_id')}"

        pm25_aqi = _pm25_to_us_aqi_val(pm25_v)
        effective_aqi = pm25_aqi if pm25_aqi is not None else model_aqi_v
        cat_lbl = _aqi_category_label(effective_aqi)

        rows.append({
            "City": cname,
            "Province": cinfo.get("province", "Pakistan"),
            "Tier": str(cinfo.get("tier", "major")),
            "lat": clat,
            "lon": clon,
            "PM2.5 (µg/m³)": round(pm25_v, 1) if pm25_v is not None else None,
            "PM10 (µg/m³)": round(pm10_v, 1) if pm10_v is not None else None,
            "US AQI": int(round(effective_aqi)) if effective_aqi is not None else None,
            "Model US AQI": int(round(model_aqi_v)) if model_aqi_v is not None else None,
            "Category": cat_lbl,
            "Wind (km/h)": round(wind_v, 1) if wind_v is not None else None,
            "Temp (°C)": round(temp_v, 1) if temp_v is not None else None,
            "Data Source": source_lbl,
            "Updated (PKT)": f"{upd_time} PKT",
        })

    out = pd.DataFrame(rows)
    if not out.empty and "US AQI" in out.columns:
        out = out.sort_values(by="US AQI", ascending=False, na_position="last").reset_index(drop=True)
    if not out.empty:
        _save_multi_city_cache(out)
    return out


def fetch_city_areas_snapshot(
    city: str,
    lat: float,
    lon: float,
    use_live: bool = True,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """
    Fetches real Open-Meteo API + Sensor.Community readings for every verified neighborhood/area
    inside the selected/searched city (e.g. Sargodha, Lahore, Karachi, Islamabad).
    """
    clean_city = (city or "").strip()
    area_points: list[dict[str, Any]] = []
    if clean_city in CITY_AREAS:
        area_points = [dict(p) for p in CITY_AREAS[clean_city]]
    else:
        for k, v in CITY_AREAS.items():
            if k.lower() == clean_city.lower():
                area_points = [dict(p) for p in v]
                break

    # If city is not in CITY_AREAS, generate real 8-point N/E/S/W/Central district coordinates (~4 km spread)
    if not area_points:
        cos_lat = max(0.2, math.cos(math.radians(lat)))
        dlat = 4.5 / 111.32
        dlon = 4.5 / (111.32 * cos_lat)
        offsets = [
            ("City Center", 0.0, 0.0),
            ("North Zone", dlat, 0.0),
            ("South Zone", -dlat, 0.0),
            ("East Zone", 0.0, dlon),
            ("West Zone", 0.0, -dlon),
            ("North-East Sector", dlat * 0.75, dlon * 0.75),
            ("South-West Sector", -dlat * 0.75, -dlon * 0.75),
        ]
        area_points = [{"area": f"{clean_city} — {lbl}", "lat": round(lat + la, 4), "lon": round(lon + lo, 4)} for lbl, la, lo in offsets]

    cache_key = f"city_areas::{clean_city.lower()}"
    if not use_live:
        store = _read_cache_store()
        entry = store.get(cache_key)
        if isinstance(entry, dict) and entry.get("records"):
            return pd.DataFrame(entry["records"])

    lats = ",".join(str(p["lat"]) for p in area_points)
    lons = ",".join(str(p["lon"]) for p in area_points)

    aq_list: list[dict[str, Any]] = []
    wx_list: list[dict[str, Any]] = []
    try:
        aq_r = requests.get(
            AIR_QUALITY_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "timezone": "Asia/Karachi",
                "current": "pm2_5,pm10,dust,us_aqi",
            },
            timeout=timeout,
        )
        aq_r.raise_for_status()
        aq_d = aq_r.json()
        aq_list = aq_d if isinstance(aq_d, list) else [aq_d]

        wx_r = requests.get(
            WEATHER_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "timezone": "Asia/Karachi",
                "current": "temperature_2m,wind_speed_10m",
            },
            timeout=timeout,
        )
        wx_r.raise_for_status()
        wx_d = wx_r.json()
        wx_list = wx_d if isinstance(wx_d, list) else [wx_d]
    except Exception:
        store = _read_cache_store()
        entry = store.get(cache_key)
        if isinstance(entry, dict) and entry.get("records"):
            return pd.DataFrame(entry["records"])
        return pd.DataFrame()

    pk_sensors = fetch_pakistan_ground_sensors(timeout=min(timeout, 4.0)) if use_live else []
    prov_name = str(CITIES.get(clean_city, {}).get("province", "Pakistan"))
    rows: list[dict[str, Any]] = []
    for idx, pt in enumerate(area_points):
        alat, alon = float(pt["lat"]), float(pt["lon"])
        a_item = aq_list[idx].get("current", {}) if idx < len(aq_list) and isinstance(aq_list[idx], dict) else {}
        w_item = wx_list[idx].get("current", {}) if idx < len(wx_list) and isinstance(wx_list[idx], dict) else {}

        pm25_v = _num(a_item.get("pm2_5"))
        pm10_v = _num(a_item.get("pm10"))
        model_aqi_v = _num(a_item.get("us_aqi"))
        wind_v = _num(w_item.get("wind_speed_10m"))
        temp_v = _num(w_item.get("temperature_2m"))
        upd_time = str(a_item.get("time") or w_item.get("time") or now_pkt_str("%Y-%m-%d %H:%M"))
        src_lbl = "Open-Meteo CAMS (Area Coords)"

        nearby = [
            (s, _haversine_km(alat, alon, float(s["lat"]), float(s["lon"])))
            for s in pk_sensors
            if _haversine_km(alat, alon, float(s["lat"]), float(s["lon"])) <= 5.0 and s.get("pm2_5") is not None
        ]
        if nearby:
            best_s, _ = min(nearby, key=lambda x: x[1])
            pm25_v = float(best_s["pm2_5"])
            src_lbl = f"Sensor.Community #{best_s.get('sensor_id')}"

        pm25_aqi = _pm25_to_us_aqi_val(pm25_v)
        effective_aqi = pm25_aqi if pm25_aqi is not None else model_aqi_v
        rows.append({
            "City": str(pt["area"]),
            "ParentCity": clean_city,
            "Province": prov_name,
            "lat": alat,
            "lon": alon,
            "PM2.5 (µg/m³)": round(pm25_v, 1) if pm25_v is not None else None,
            "PM10 (µg/m³)": round(pm10_v, 1) if pm10_v is not None else None,
            "US AQI": int(round(effective_aqi)) if effective_aqi is not None else None,
            "Model US AQI": int(round(model_aqi_v)) if model_aqi_v is not None else None,
            "Category": _aqi_category_label(effective_aqi),
            "Wind (km/h)": round(wind_v, 1) if wind_v is not None else None,
            "Temp (°C)": round(temp_v, 1) if temp_v is not None else None,
            "Data Source": src_lbl,
            "Updated (PKT)": f"{upd_time} PKT",
        })

    area_df = pd.DataFrame(rows)
    if not area_df.empty and "US AQI" in area_df.columns:
        area_df = area_df.sort_values(by="US AQI", ascending=False, na_position="last").reset_index(drop=True)
        with _CACHE_LOCK:
            store = _read_cache_store()
            store[cache_key] = {
                "fetched_pkt": now_pkt_str(),
                "records": area_df.where(pd.notna(area_df), None).to_dict(orient="records"),
            }
            _write_cache_store(store)
    return area_df


def save_cache(
    city: str,
    frame: pd.DataFrame,
    daily_wx: pd.DataFrame,
    source_label: str,
    api_fetched_pkt: str,
) -> None:
    """Existing compatibility cache saver (JSON + CSV)."""
    try:
        with _CACHE_LOCK:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            store = _read_cache_store()
            clean_f = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
            if not clean_f.empty and "timestamp" in clean_f.columns:
                clean_f["timestamp"] = pd.to_datetime(clean_f["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")

            store[city] = {
                "fetched_pkt": api_fetched_pkt,
                "source_label": source_label,
                "records": clean_f.where(pd.notna(clean_f), None).to_dict(orient="records") if not clean_f.empty else [],
                "daily_wx": daily_wx.where(pd.notna(daily_wx), None).to_dict(orient="records") if isinstance(daily_wx, pd.DataFrame) and not daily_wx.empty else [],
            }
            _write_cache_store(store)

            parts: list[pd.DataFrame] = []
            for cname, c_entry in store.items():
                if isinstance(c_entry, dict) and c_entry.get("records"):
                    part = pd.DataFrame(c_entry["records"])
                    part["cache_city"] = cname
                    part["cache_fetched_pkt"] = c_entry.get("fetched_pkt", "")
                    parts.append(part)
            if parts:
                pd.concat(parts, ignore_index=True).to_csv(CACHE_CSV, index=False)
    except Exception as exc:
        logger.warning("Failed saving cache: %s", exc)


def load_cache(city: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str, str] | None:
    """Existing compatibility cache loader."""
    try:
        store = _read_cache_store()
        entry = store.get(city)
        if not isinstance(entry, dict) or not entry.get("records"):
            return None
        df = pd.DataFrame(entry["records"])
        if df.empty:
            return None
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        for col in FRAME_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        df = df[FRAME_COLUMNS]
        daily_wx = pd.DataFrame(entry.get("daily_wx") or [])
        fetched_pkt = str(entry.get("fetched_pkt") or "Unknown")
        src_label = f"Local Cache (Fetched {fetched_pkt})"
        last_row = _pick_current_row(df)
        last_ts = last_row.get("timestamp") if isinstance(last_row, pd.Series) else None
        current_snap: dict[str, Any] = {
            "timestamp": str(pd.Timestamp(last_ts).strftime("%Y-%m-%d %H:%M")) if pd.notna(last_ts) else "N/A",
            "pm2_5": _num(last_row.get("pm2_5")),
            "pm10": _num(last_row.get("pm10")),
            "dust": _num(last_row.get("dust")),
            "us_aqi": _num(last_row.get("us_aqi")),
            "european_aqi": _num(last_row.get("european_aqi")),
            "temperature": _num(last_row.get("temperature")),
            "humidity": _num(last_row.get("humidity")),
            "wind_speed": _num(last_row.get("wind_speed")),
            "weather_code": last_row.get("weather_code"),
        }
        return df, daily_wx, current_snap, src_label, fetched_pkt
    except Exception:
        return None


def demo_series(city: str, hours: int = 72) -> pd.DataFrame:
    """Labeled synthetic fallback series (explicitly marked as Synthetic Sample Dataset)."""
    n_hrs = max(12, int(hours))
    seed_val = sum((i + 1) * ord(ch) for i, ch in enumerate(city)) % (2**31 - 1)
    rng = np.random.default_rng(seed_val)
    end_dt = datetime.now(PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    idx = pd.date_range(end=end_dt, periods=n_hrs, freq="h")
    hr_arr = idx.hour.to_numpy()

    diurnal = 0.65 + 0.45 * np.cos((hr_arr - 5.0) * 2.0 * np.pi / 24.0)
    wind = np.clip(11.0 - 4.0 * np.cos((hr_arr - 14.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 2.2, n_hrs), 1.5, 38.0)
    temp = np.clip(22.0 - 6.5 * np.cos((hr_arr - 14.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 1.4, n_hrs), 3.0, 44.0)
    hum = np.clip(58.0 + 16.0 * np.cos((hr_arr - 5.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 5.0, n_hrs), 15.0, 96.0)

    base_pm25 = 52.0 + (sum(ord(c) for c in city) % 35)
    pm25 = np.clip(base_pm25 * diurnal * (12.0 / np.maximum(wind, 4.0)) + rng.normal(0.0, 6.0, n_hrs), 8.0, 320.0)
    pm10 = np.clip(pm25 * 1.65 + rng.normal(5.0, 10.0, n_hrs), 12.0, 520.0)
    dust = np.clip(pm10 * 0.45 + rng.normal(2.0, 4.0, n_hrs), 2.0, 250.0)
    us_aqi = np.clip(pm25 * 2.1, 25.0, 420.0)
    eu_aqi = np.clip(pm25 * 1.35, 15.0, 250.0)

    cinfo = CITIES.get(city, {})
    df = pd.DataFrame({
        "station_id": station_id_for(city, cinfo),
        "city": city,
        "timestamp": idx,
        "pm2_5": np.round(pm25, 1),
        "pm10": np.round(pm10, 1),
        "dust": np.round(dust, 1),
        "us_aqi": np.round(us_aqi, 0),
        "european_aqi": np.round(eu_aqi, 0),
        "wind_speed": np.round(wind, 1),
        "wind_direction": np.round(rng.uniform(0.0, 360.0, n_hrs), 0),
        "wind_gusts": np.round(wind * 1.35, 1),
        "temperature": np.round(temp, 1),
        "apparent_temperature": np.round(temp - 1.2, 1),
        "humidity": np.round(hum, 0),
        "surface_pressure": np.round(1013.0 + rng.normal(0.0, 2.5, n_hrs), 1),
        "cloud_cover": np.round(np.clip(rng.normal(25.0, 18.0, n_hrs), 0.0, 100.0), 0),
        "precipitation": np.zeros(n_hrs),
        "rain": np.zeros(n_hrs),
        "snowfall": np.zeros(n_hrs),
        "visibility": np.round(np.clip(8000.0 - pm25 * 12.0, 800.0, 15000.0), 0),
        "uv_index": np.round(np.clip(6.0 * np.sin(np.pi * (hr_arr - 6.0) / 12.0), 0.0, 10.0), 1),
        "weather_code": np.where(pm25 > 110.0, 45, np.where(pm25 > 65.0, 2, 0)),
        "data_origin": "Synthetic Sample Dataset",
    })
    return df[FRAME_COLUMNS]


def get_live_data(
    city: str,
    use_live: bool = True,
    custom_coords: dict[str, Any] | None = None,
) -> LiveResult:
    """Main existing data loader: live API -> local cache -> labeled synthetic fallback."""
    now_pkt = now_pkt_str()
    lat = float(custom_coords["lat"]) if (custom_coords and _num(custom_coords.get("lat")) is not None) else float(CITIES.get(city, CITIES["Bahawalpur"])["lat"])
    lon = float(custom_coords["lon"]) if (custom_coords and _num(custom_coords.get("lon")) is not None) else float(CITIES.get(city, CITIES["Bahawalpur"])["lon"])

    if not use_live:
        cached = load_cache(city)
        if cached is not None:
            f, dwx, curr, slabel, fetched = cached
            return LiveResult(
                city=city,
                frame=f,
                daily_wx=dwx,
                mode="cached",
                source_label=slabel,
                message=f"Live API polling disabled. Serving cached observation from {fetched} PKT.",
                now_pkt=now_pkt,
                api_fetched_pkt=fetched,
                lat=lat,
                lon=lon,
                current=curr,
            )
        syn = demo_series(city)
        syn_row = _pick_current_row(syn)
        syn_ts = syn_row.get("timestamp") if isinstance(syn_row, pd.Series) else None
        syn_curr = {
            "timestamp": str(pd.Timestamp(syn_ts).strftime("%Y-%m-%d %H:%M")) if pd.notna(syn_ts) else now_pkt,
            "pm2_5": _num(syn_row.get("pm2_5")),
            "pm10": _num(syn_row.get("pm10")),
            "dust": _num(syn_row.get("dust")),
            "us_aqi": _num(syn_row.get("us_aqi")),
            "european_aqi": _num(syn_row.get("european_aqi")),
            "temperature": _num(syn_row.get("temperature")),
            "humidity": _num(syn_row.get("humidity")),
            "wind_speed": _num(syn_row.get("wind_speed")),
            "weather_code": syn_row.get("weather_code"),
            "lat": lat,
            "lon": lon,
        }
        return LiveResult(
            city=city,
            frame=syn,
            daily_wx=pd.DataFrame(),
            mode="synthetic",
            source_label="Synthetic Sample Dataset",
            message="Live API polling disabled; no cache available, showing labeled synthetic data.",
            now_pkt=now_pkt,
            api_fetched_pkt=now_pkt,
            lat=lat,
            lon=lon,
            current=syn_curr,
        )

    try:
        frame, daily_wx, curr, _, src_ts = fetch_live(city, custom_coords=custom_coords)
        fetched_pkt = now_pkt_str()
        save_cache(city, frame, daily_wx, "Open-Meteo Model Estimate", fetched_pkt)
        return LiveResult(
            city=city,
            frame=frame,
            daily_wx=daily_wx,
            mode="live",
            source_label="Open-Meteo Model Estimate",
            message=f"Source Timestamp: {src_ts} PKT | API Request: {fetched_pkt}",
            now_pkt=now_pkt,
            api_fetched_pkt=fetched_pkt,
            lat=lat,
            lon=lon,
            current=curr,
        )
    except Exception as exc:
        reason = str(exc)
        cached = load_cache(city)
        if cached is not None:
            f, dwx, curr, _, fetched = cached
            return LiveResult(
                city=city,
                frame=f,
                daily_wx=dwx,
                mode="cached",
                source_label=f"Local Cache (Fetched {fetched} PKT)",
                message=f"Live API unavailable ({reason}). Serving cached observation from {fetched} PKT.",
                now_pkt=now_pkt,
                api_fetched_pkt=fetched,
                lat=lat,
                lon=lon,
                current=curr,
            )
        syn = demo_series(city)
        syn_row = _pick_current_row(syn)
        syn_ts = syn_row.get("timestamp") if isinstance(syn_row, pd.Series) else None
        syn_curr = {
            "timestamp": str(pd.Timestamp(syn_ts).strftime("%Y-%m-%d %H:%M")) if pd.notna(syn_ts) else now_pkt,
            "pm2_5": _num(syn_row.get("pm2_5")),
            "pm10": _num(syn_row.get("pm10")),
            "dust": _num(syn_row.get("dust")),
            "us_aqi": _num(syn_row.get("us_aqi")),
            "european_aqi": _num(syn_row.get("european_aqi")),
            "temperature": _num(syn_row.get("temperature")),
            "humidity": _num(syn_row.get("humidity")),
            "wind_speed": _num(syn_row.get("wind_speed")),
            "weather_code": syn_row.get("weather_code"),
            "lat": lat,
            "lon": lon,
        }
        return LiveResult(
            city=city,
            frame=syn,
            daily_wx=pd.DataFrame(),
            mode="synthetic",
            source_label="Synthetic Sample Dataset",
            message=f"Live API unavailable ({reason}). No cache available; showing labeled synthetic data.",
            now_pkt=now_pkt,
            api_fetched_pkt=now_pkt,
            lat=lat,
            lon=lon,
            current=syn_curr,
        )


def log_five_minute_snapshot(
    cities: list[str] | None = None,
    timeout: float = 10.0,
) -> int:
    """Valid observations ko airguard_5min_history.csv aur SQLite mn append krta hai (duplicate/fake nahi)."""
    init_db()
    target_cities = [c for c in (cities or list(CITIES.keys())) if c in CITIES]
    if not target_cities:
        return 0

    lats = ",".join(str(CITIES[c]["lat"]) for c in target_cities)
    lons = ",".join(str(CITIES[c]["lon"]) for c in target_cities)

    with _LOGGER_LOCK:
        try:
            aq_r = requests.get(
                AIR_QUALITY_URL,
                params={"latitude": lats, "longitude": lons, "timezone": "Asia/Karachi", "current": "pm2_5,pm10,dust,us_aqi"},
                timeout=timeout,
            )
            aq_r.raise_for_status()
            wx_r = requests.get(
                WEATHER_URL,
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "timezone": "Asia/Karachi",
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation,surface_pressure,cloud_cover,uv_index",
                },
                timeout=timeout,
            )
            wx_r.raise_for_status()
        except Exception as exc:
            logger.warning("5-minute background poll skipped (offline/error): %s", exc)
            return 0

        aq_raw = aq_r.json()
        wx_raw = wx_r.json()
        aq_items = aq_raw if isinstance(aq_raw, list) else [aq_raw]
        wx_items = wx_raw if isinstance(wx_raw, list) else [wx_raw]

        now_utc_dt = datetime.now(UTC_TZ)
        now_utc_str = now_utc_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

        existing_ids: set[str] = set()
        last_src_by_city: dict[str, str] = {}
        if AUTO_LOG_CSV.exists() and AUTO_LOG_CSV.stat().st_size > 0:
            try:
                old_df = pd.read_csv(AUTO_LOG_CSV)
                if "record_id" in old_df.columns:
                    existing_ids.update(old_df["record_id"].dropna().astype(str).tolist())
                if {"city_name", "source_timestamp"}.issubset(old_df.columns):
                    for cname, grp in old_df.groupby("city_name"):
                        last_src_by_city[str(cname)] = str(grp["source_timestamp"].iloc[-1])
            except Exception:
                pass

        new_rows: list[dict[str, Any]] = []
        for idx, cname in enumerate(target_cities):
            cinfo = CITIES[cname]
            a_curr = aq_items[idx].get("current", {}) if idx < len(aq_items) and isinstance(aq_items[idx], dict) else {}
            w_curr = wx_items[idx].get("current", {}) if idx < len(wx_items) and isinstance(wx_items[idx], dict) else {}

            pm25_v = _num(a_curr.get("pm2_5"))
            pm10_v = _num(a_curr.get("pm10"))
            aqi_v = _num(a_curr.get("us_aqi"))
            if pm25_v is None and pm10_v is None and aqi_v is None:
                continue

            src_ts = str(a_curr.get("time") or w_curr.get("time") or now_pkt_str("%Y-%m-%d %H:%M"))
            now_pkt_dt = datetime.now(PKT_TZ)
            pkt_str = now_pkt_dt.strftime("%Y-%m-%d %H:%M:%S PKT")
            bucket_5m = now_pkt_dt.strftime("%Y%m%d%H") + f"{(now_pkt_dt.minute // 5) * 5:02d}"
            rec_id = f"{cinfo['id']}-{bucket_5m}"
            if rec_id in existing_ids:
                continue

            prev_src = last_src_by_city.get(cname)
            status = "Reused Latest Hourly Model Observation" if (prev_src and prev_src == src_ts) else "New Upstream Observation"

            row_dict = {
                "record_id": rec_id,
                "timestamp_utc": now_utc_str,
                "timestamp_pkt": pkt_str,
                "city_id": cinfo["id"],
                "city_name": cname,
                "province": cinfo.get("province", "Pakistan"),
                "latitude": float(cinfo["lat"]),
                "longitude": float(cinfo["lon"]),
                "location_type": "City Model Grid",
                "aqi": aqi_v,
                "pm25": pm25_v,
                "pm10": pm10_v,
                "dust": _num(a_curr.get("dust")),
                "temperature": _num(w_curr.get("temperature_2m")),
                "apparent_temperature": _num(w_curr.get("apparent_temperature")),
                "humidity": _num(w_curr.get("relative_humidity_2m")),
                "wind_speed": _num(w_curr.get("wind_speed_10m")),
                "wind_direction": _num(w_curr.get("wind_direction_10m")),
                "precipitation": _num(w_curr.get("precipitation")),
                "pressure": _num(w_curr.get("surface_pressure")),
                "cloud_cover": _num(w_curr.get("cloud_cover")),
                "uv_index": _num(w_curr.get("uv_index")),
                "data_source": "Open-Meteo Model Estimate",
                "source_timestamp": src_ts,
                "data_status": status,
            }
            new_rows.append(row_dict)
            existing_ids.add(rec_id)
            last_src_by_city[cname] = src_ts

        if not new_rows:
            return 0

        new_df = pd.DataFrame(new_rows)
        write_header = not AUTO_LOG_CSV.exists() or AUTO_LOG_CSV.stat().st_size == 0
        new_df.to_csv(AUTO_LOG_CSV, mode="a", header=write_header, index=False)

        insert_sql = """
        INSERT OR IGNORE INTO logged_observations (
            record_id, timestamp_utc, timestamp_pkt, city_id, city_name,
            province, latitude, longitude, location_type, aqi, pm25,
            pm10, dust, temperature, apparent_temperature, humidity,
            wind_speed, wind_direction, precipitation, pressure,
            cloud_cover, uv_index, data_source, source_timestamp, data_status
        ) VALUES (
            :record_id, :timestamp_utc, :timestamp_pkt, :city_id, :city_name,
            :province, :latitude, :longitude, :location_type, :aqi, :pm25,
            :pm10, :dust, :temperature, :apparent_temperature, :humidity,
            :wind_speed, :wind_direction, :precipitation, :pressure,
            :cloud_cover, :uv_index, :data_source, :source_timestamp, :data_status
        )
        """
        with _db_connect() as conn:
            conn.executemany(insert_sql, new_rows)
            conn.commit()

        # Retain ~1 month (30 days) of real logged records cleanly (only trim records strictly older than 30 days)
        try:
            cutoff_pkt = datetime.now(PKT_TZ).replace(tzinfo=None) - timedelta(days=LOG_RETENTION_DAYS)
            full_df = pd.read_csv(AUTO_LOG_CSV) if AUTO_LOG_CSV.exists() and AUTO_LOG_CSV.stat().st_size > 0 else pd.DataFrame()
            if not full_df.empty and "timestamp_pkt" in full_df.columns:
                ts_all = pd.to_datetime(full_df["timestamp_pkt"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
                expired_mask = ts_all.notna() & (ts_all < pd.Timestamp(cutoff_pkt))
                if expired_mask.any():
                    kept_30d = full_df.loc[~expired_mask].reset_index(drop=True)
                    expired_ids = [{"record_id": str(rid)} for rid in full_df.loc[expired_mask, "record_id"].dropna().tolist()] if "record_id" in full_df.columns else []
                    fd_r, tmp_r = tempfile.mkstemp(dir=str(AUTO_LOG_CSV.parent), suffix=".csv")
                    os.close(fd_r)
                    try:
                        kept_30d.to_csv(tmp_r, index=False)
                        os.replace(tmp_r, AUTO_LOG_CSV)
                    finally:
                        if os.path.exists(tmp_r):
                            try:
                                os.remove(tmp_r)
                            except OSError:
                                pass
                    if expired_ids:
                        with _db_connect() as conn:
                            conn.executemany("DELETE FROM logged_observations WHERE record_id = :record_id", expired_ids)
                            conn.commit()
        except Exception as exc:
            logger.debug("30-day retention check skipped: %s", exc)

        return len(new_rows)


def start_background_logger(interval_seconds: int = 300) -> None:
    """Single daemon thread start krta hai jo har 5 minutes (300s) mn log krta hai."""
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return
        _SCHEDULER_STARTED = True

    def _worker() -> None:
        while True:
            try:
                if _LOGGER_ENABLED:
                    log_five_minute_snapshot()
            except Exception as exc:
                logger.warning("Background 5-min worker error: %s", exc)
            time.sleep(max(30, int(interval_seconds)))

    th = threading.Thread(target=_worker, name="smartcity-5min-logger", daemon=True)
    th.start()


def load_logged_history() -> pd.DataFrame:
    """5-minute logged CSV history load krta hai (CSV missing/empty ho to SQLite fallback use krta hai)."""
    df = pd.DataFrame()
    if AUTO_LOG_CSV.exists() and AUTO_LOG_CSV.stat().st_size > 0:
        try:
            df = pd.read_csv(AUTO_LOG_CSV)
        except Exception:
            df = pd.DataFrame()

    if df.empty and DB_PATH.exists():
        try:
            with _db_connect() as conn:
                df = pd.read_sql_query("SELECT * FROM logged_observations", conn)
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        return pd.DataFrame()
    if "timestamp_pkt" in df.columns:
        parsed = pd.to_datetime(df["timestamp_pkt"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
        df["_ts_sort"] = parsed
        df = df.sort_values("_ts_sort", na_position="last").drop(columns=["_ts_sort"]).reset_index(drop=True)
    return df


def _trash_csv_path() -> Path:
    """Returns persistent Bin/Trash CSV path alongside cache storage."""
    return CACHE_DIR / "airguard_trash_bin.csv"


def _atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    """Atomically writes DataFrame to target CSV via temp file replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".csv")
    os.close(fd)
    try:
        df.to_csv(tmp_name, index=False)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _move_rows_to_trash(deleted_df: pd.DataFrame) -> int:
    """Appends deleted rows to persistent Bin CSV with deleted_at_pkt metadata."""
    if deleted_df is None or deleted_df.empty:
        return 0
    staged = deleted_df.copy()
    staged["deleted_at_pkt"] = datetime.now(PKT_TZ).strftime("%Y-%m-%d %H:%M:%S PKT")

    trash_path = _trash_csv_path()
    existing = pd.DataFrame()
    if trash_path.exists() and trash_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(trash_path)
        except Exception:
            existing = pd.DataFrame()

    combined = pd.concat([existing, staged], ignore_index=True) if not existing.empty else staged
    if "record_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["record_id"], keep="last").reset_index(drop=True)
    _atomic_write_csv(combined, trash_path)
    return int(len(staged))


def load_trash_records() -> pd.DataFrame:
    """Loads all deleted CSV records currently in the persistent Bin/Trash store (newest deleted first)."""
    trash_path = _trash_csv_path()
    if not trash_path.exists() or trash_path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(trash_path)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()
    if "deleted_at_pkt" in df.columns:
        parsed_del = pd.to_datetime(df["deleted_at_pkt"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
        df["_del_sort"] = parsed_del
        df = df.sort_values("_del_sort", ascending=False, na_position="last").drop(columns=["_del_sort"]).reset_index(drop=True)
    return df


def restore_trash_records(
    record_ids: list[str] | None = None,
    restore_all: bool = False,
) -> tuple[int, int]:
    """
    Moves selected (or all) records from the Bin back into AUTO_LOG_CSV & SQLite without duplicate record_ids.
    Returns: (restored_count, remaining_in_bin)
    """
    init_db()
    with _LOGGER_LOCK:
        trash_df = load_trash_records()
        if trash_df.empty:
            return 0, 0

        if restore_all:
            mask_res = pd.Series(True, index=trash_df.index)
        else:
            target_ids = {str(r).strip() for r in (record_ids or []) if r is not None and str(r).strip()}
            if not target_ids or "record_id" not in trash_df.columns:
                return 0, int(len(trash_df))
            mask_res = trash_df["record_id"].astype(str).isin(target_ids)

        res_rows = trash_df.loc[mask_res].copy()
        if res_rows.empty:
            return 0, int(len(trash_df))

        rem_trash = trash_df.loc[~mask_res].reset_index(drop=True)
        if "deleted_at_pkt" in res_rows.columns:
            res_rows = res_rows.drop(columns=["deleted_at_pkt"])

        main_df = pd.DataFrame()
        if AUTO_LOG_CSV.exists() and AUTO_LOG_CSV.stat().st_size > 0:
            try:
                main_df = pd.read_csv(AUTO_LOG_CSV)
            except Exception:
                main_df = pd.DataFrame()

        if main_df.empty:
            merged_df = res_rows.reset_index(drop=True)
            to_insert = res_rows
        else:
            existing_ids = set(main_df["record_id"].dropna().astype(str).tolist()) if "record_id" in main_df.columns else set()
            if "record_id" in res_rows.columns and existing_ids:
                to_insert = res_rows[~res_rows["record_id"].astype(str).isin(existing_ids)].copy()
            else:
                to_insert = res_rows
            merged_df = pd.concat([main_df, to_insert], ignore_index=True) if not to_insert.empty else main_df
            if "record_id" in merged_df.columns:
                merged_df = merged_df.drop_duplicates(subset=["record_id"], keep="first").reset_index(drop=True)

        if "timestamp_pkt" in merged_df.columns and not merged_df.empty:
            ts_s = pd.to_datetime(merged_df["timestamp_pkt"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
            merged_df["_ts_s"] = ts_s
            merged_df = merged_df.sort_values("_ts_s", na_position="last").drop(columns=["_ts_s"]).reset_index(drop=True)

        _atomic_write_csv(merged_df, AUTO_LOG_CSV)
        _atomic_write_csv(rem_trash, _trash_csv_path())

        # Re-insert restored rows into SQLite logged_observations cleanly
        if not to_insert.empty and "record_id" in to_insert.columns:
            db_cols = [
                "record_id", "timestamp_utc", "timestamp_pkt", "city_id", "city_name",
                "province", "latitude", "longitude", "location_type", "aqi", "pm25",
                "pm10", "dust", "temperature", "apparent_temperature", "humidity",
                "wind_speed", "wind_direction", "precipitation", "pressure",
                "cloud_cover", "uv_index", "data_source", "source_timestamp", "data_status",
            ]
            sql_rows: list[dict[str, Any]] = []
            for _, r in to_insert.iterrows():
                item: dict[str, Any] = {}
                for col in db_cols:
                    v = r[col] if col in to_insert.columns else None
                    item[col] = None if (isinstance(v, float) and pd.isna(v)) else v
                if item.get("record_id"):
                    sql_rows.append(item)
            if sql_rows:
                insert_sql = """
                INSERT OR IGNORE INTO logged_observations (
                    record_id, timestamp_utc, timestamp_pkt, city_id, city_name,
                    province, latitude, longitude, location_type, aqi, pm25,
                    pm10, dust, temperature, apparent_temperature, humidity,
                    wind_speed, wind_direction, precipitation, pressure,
                    cloud_cover, uv_index, data_source, source_timestamp, data_status
                ) VALUES (
                    :record_id, :timestamp_utc, :timestamp_pkt, :city_id, :city_name,
                    :province, :latitude, :longitude, :location_type, :aqi, :pm25,
                    :pm10, :dust, :temperature, :apparent_temperature, :humidity,
                    :wind_speed, :wind_direction, :precipitation, :pressure,
                    :cloud_cover, :uv_index, :data_source, :source_timestamp, :data_status
                )
                """
                with _db_connect() as conn:
                    conn.executemany(insert_sql, sql_rows)
                    conn.commit()

        return int(len(to_insert)), int(len(rem_trash))


def empty_trash_records(
    record_ids: list[str] | None = None,
    delete_all: bool = False,
) -> tuple[int, int]:
    """
    Permanently removes selected rows or empties the entire Bin/Trash store.
    Returns: (removed_count, remaining_in_bin)
    """
    with _LOGGER_LOCK:
        trash_df = load_trash_records()
        if trash_df.empty:
            return 0, 0
        if delete_all:
            cnt = int(len(trash_df))
            _atomic_write_csv(pd.DataFrame(columns=trash_df.columns), _trash_csv_path())
            return cnt, 0
        target_ids = {str(r).strip() for r in (record_ids or []) if r is not None and str(r).strip()}
        if not target_ids or "record_id" not in trash_df.columns:
            return 0, int(len(trash_df))
        mask_rm = trash_df["record_id"].astype(str).isin(target_ids)
        cnt = int(mask_rm.sum())
        if cnt == 0:
            return 0, int(len(trash_df))
        rem = trash_df.loc[~mask_rm].reset_index(drop=True)
        _atomic_write_csv(rem, _trash_csv_path())
        return cnt, int(len(rem))


def delete_logged_records(
    start_pkt: datetime | None = None,
    end_pkt: datetime | None = None,
    delete_all: bool = False,
    record_ids: list[str] | None = None,
    move_to_trash: bool = True,
) -> tuple[int, int, str]:
    """
    Backup bana kr atomic temp file replacement k zariye matching records CSV aur SQLite sy delete krta hai.
    Deleted records ko persistent Bin/Trash CSV mn move krta hai (ta k user baad mn restore kr sky).
    Return: (deleted_count, total_before, backup_path_str)
    """
    init_db()
    with _LOGGER_LOCK:
        df = load_logged_history()
        total_before = int(len(df))
        if total_before == 0:
            return 0, 0, ""

        deleted_slice = pd.DataFrame()
        if record_ids is not None:
            target_ids = {str(r).strip() for r in record_ids if r is not None and str(r).strip()}
            if not target_ids or "record_id" not in df.columns:
                return 0, total_before, ""
            mask_del = df["record_id"].astype(str).isin(target_ids)
            deleted_count = int(mask_del.sum())
            if deleted_count == 0:
                return 0, total_before, ""
            backup_dir = CACHE_DIR / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(PKT_TZ).strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"backup_before_delete_{stamp}.csv"
            df.to_csv(backup_path, index=False)
            deleted_slice = df.loc[mask_del].copy()
            kept_df = df[~mask_del].reset_index(drop=True)
            del_params = [{"record_id": str(rid)} for rid in df.loc[mask_del, "record_id"].dropna().tolist()]
            if del_params:
                with _db_connect() as conn:
                    conn.executemany("DELETE FROM logged_observations WHERE record_id = :record_id", del_params)
                    conn.commit()
        else:
            backup_dir = CACHE_DIR / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(PKT_TZ).strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"backup_before_delete_{stamp}.csv"
            df.to_csv(backup_path, index=False)

            if delete_all:
                deleted_count = total_before
                deleted_slice = df.copy()
                kept_df = pd.DataFrame(columns=df.columns)
                with _db_connect() as conn:
                    conn.execute("DELETE FROM logged_observations")
                    conn.commit()
            else:
                ts_series = pd.to_datetime(
                    df.get("timestamp_pkt", pd.Series(dtype=str)).astype(str).str.replace(" PKT", "", regex=False),
                    errors="coerce",
                )
                mask_del = pd.Series(False, index=df.index)
                if start_pkt is not None:
                    s_naive = start_pkt.astimezone(PKT_TZ).replace(tzinfo=None) if start_pkt.tzinfo else start_pkt
                    mask_del = mask_del | (ts_series >= pd.Timestamp(s_naive))
                if end_pkt is not None:
                    e_naive = end_pkt.astimezone(PKT_TZ).replace(tzinfo=None) if end_pkt.tzinfo else end_pkt
                    mask_del = mask_del & (ts_series <= pd.Timestamp(e_naive)) if start_pkt is not None else (ts_series <= pd.Timestamp(e_naive))

                deleted_count = int(mask_del.sum())
                deleted_slice = df.loc[mask_del].copy()
                kept_df = df[~mask_del].reset_index(drop=True)

                if deleted_count > 0 and "record_id" in df.columns:
                    del_ids = [{"record_id": str(rid)} for rid in df.loc[mask_del, "record_id"].dropna().tolist()]
                    if del_ids:
                        with _db_connect() as conn:
                            conn.executemany("DELETE FROM logged_observations WHERE record_id = :record_id", del_ids)
                            conn.commit()

        if move_to_trash and not deleted_slice.empty:
            _move_rows_to_trash(deleted_slice)

        _atomic_write_csv(kept_df, AUTO_LOG_CSV)
        return deleted_count, total_before, str(backup_path)
    