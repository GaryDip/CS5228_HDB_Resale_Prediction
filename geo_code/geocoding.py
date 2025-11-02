import os
import re
import json
import time
import argparse
from typing import Dict
import pandas as pd
import requests
from tqdm import tqdm


# ===== Configuration Parameters =====
REQUESTS_PER_SECOND = 5
MAX_RETRY = 6
BACKOFF_BASE = 1.6
CACHE_PATH = "geocode_cache.json"

# Address abbreviation mappings for normalization
ABBR = {
    r"\bave\.?\b": "avenue",
    r"\brd\.?\b": "road", 
    r"\bst\.?\b": "street",
    r"\bdr\.?\b": "drive",
}


def clean(s: str) -> str:
    """
    Clean and normalize string by removing extra whitespace.
    
    Args:
        s: Input string to clean
        
    Returns:
        Cleaned string with normalized whitespace
    """
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s.strip())


def norm_block(x: str) -> str:
    """
    Normalize block number by removing spaces and converting to uppercase.
    
    Args:
        x: Block string to normalize
        
    Returns:
        Normalized block string
    """
    return clean(x).replace(" ", "").upper()


def norm_street(x: str) -> str:
    """
    Normalize street name by expanding abbreviations and capitalizing words.
    
    Args:
        x: Street string to normalize
        
    Returns:
        Normalized street string with proper capitalization
    """
    s = clean(x).lower()
    
    # Replace abbreviations
    for pattern, replacement in ABBR.items():
        s = re.sub(pattern, replacement, s)
    
    # Capitalize words (except pure numbers)
    words = s.split()
    normalized_words = []
    for word in words:
        if re.fullmatch(r"\d+", word):
            normalized_words.append(word)  # Keep numbers as-is
        else:
            normalized_words.append(word.capitalize())
    
    return " ".join(normalized_words)


def make_key(block: str, street: str) -> str:
    """
    Create a unique key for address lookup.
    
    Args:
        block: Block number
        street: Street name
        
    Returns:
        Unique key combining normalized block and street
    """
    return f"{norm_block(block)}|{norm_street(street)}"


def build_address(block: str, street: str) -> str:
    """
    Build full address string for geocoding.
    
    Args:
        block: Block number
        street: Street name
        
    Returns:
        Complete address string for Singapore
    """
    return f"{block} {street}, Singapore"


def load_cache(path: str) -> Dict[str, dict]:
    """
    Load geocoding cache from JSON file.
    
    Args:
        path: Path to cache file
        
    Returns:
        Dictionary containing cached geocoding results
    """
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(path: str, obj: Dict[str, dict]) -> None:
    """
    Save geocoding cache to JSON file with atomic write.
    
    Args:
        path: Path to cache file
        obj: Dictionary containing geocoding results to save
    """
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def geocode(api_key: str, address: str) -> dict:
    """
    Geocode an address using Google Maps API with retry logic.
    
    Args:
        api_key: Google Maps API key
        address: Address string to geocode
        
    Returns:
        Dictionary containing lat, lng, and status information
    """
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "key": api_key,
        "address": address,
        "components": "country:SG"
    }
    
    # Rate limiting
    time.sleep(1.0 / REQUESTS_PER_SECOND)
    last_status = "INIT"

    for attempt in range(1, MAX_RETRY + 1):
        try:
            response = requests.get(url, params=params, timeout=20)
            
            if response.status_code != 200:
                last_status = f"HTTP_{response.status_code}"
                time.sleep(BACKOFF_BASE ** attempt)
                continue
                
            data = response.json()
            status = data.get("status", "UNKNOWN_ERROR")
            last_status = status
            
            if status == "OK" and data.get("results"):
                result = data["results"][0]
                location = result["geometry"]["location"]
                return {
                    "lat": location["lat"],
                    "lng": location["lng"],
                    "status": status
                }
                
            # Handle rate limiting and errors
            if status in {"OVER_QUERY_LIMIT", "RESOURCE_EXHAUSTED", "UNKNOWN_ERROR"}:
                time.sleep(BACKOFF_BASE ** attempt)
                continue
                
            return {"lat": None, "lng": None, "status": status}
            
        except requests.RequestException as e:
            last_status = f"EXC_{type(e).__name__}"
            time.sleep(BACKOFF_BASE ** attempt)

    return {"lat": None, "lng": None, "status": last_status}


def read_with_cols(path: str) -> tuple:
    """
    Read CSV file and extract block and street column names.
    
    Args:
        path: Path to CSV file
        
    Returns:
        Tuple of (dataframe, block_column, street_column)
        
    Raises:
        ValueError: If required columns are not found
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    
    block_col = cols.get("block")
    street_col = cols.get("street")
    
    if not block_col or not street_col:
        raise ValueError(f"{path} must contain BLOCK and STREET columns")
        
    return df, block_col, street_col


def build_lookup(df_train, block_train, street_train, df_test, block_test, street_test, api_key):
    """
    Build geocoding lookup table for unique addresses in both datasets.
    
    Args:
        df_train: Training dataframe
        block_train: Block column name in training data
        street_train: Street column name in training data
        df_test: Test dataframe
        block_test: Block column name in test data
        street_test: Street column name in test data
        api_key: Google Maps API key
        
    Returns:
        Dictionary mapping address keys to geocoding results
    """
    # Combine unique addresses from both datasets
    unique_addresses = pd.concat([
        df_train[[block_train, street_train]].rename(columns={block_train: "block", street_train: "street"}),
        df_test[[block_test, street_test]].rename(columns={block_test: "block", street_test: "street"})
    ], ignore_index=True)
    
    # Create normalized columns and unique key
    unique_addresses["key"] = [make_key(b, s) for b, s in zip(unique_addresses["block"], unique_addresses["street"])]
    unique_addresses["block_norm"] = unique_addresses["block"].apply(norm_block)
    unique_addresses["street_norm"] = unique_addresses["street"].apply(norm_street)
    unique_addresses = unique_addresses.drop_duplicates("key").reset_index(drop=True)

    # Load existing cache
    cache = load_cache(CACHE_PATH)
    lookup = {}

    # Process each unique address
    for i, row in tqdm(unique_addresses.iterrows(), total=len(unique_addresses), desc="Geocoding"):
        key = row["key"]
        
        # Use cached result if available
        if key in cache:
            lookup[key] = cache[key]
            continue
            
        # Geocode new address
        address = build_address(row["BLOCK_norm"], row["STREET_norm"])
        result = geocode(api_key, address)
        
        # Store results
        cache[key] = result
        lookup[key] = result
        
        # Save cache periodically
        if i % 50 == 0:
            save_cache(CACHE_PATH, cache)

    # Final cache save
    save_cache(CACHE_PATH, cache)
    return lookup


def apply_lookup(df, block_col, street_col, lookup):
    """
    Apply geocoding lookup to dataframe and add lat/lng columns.
    
    Args:
        df: Input dataframe
        block_col: Block column name
        street_col: Street column name
        lookup: Geocoding lookup dictionary
        
    Returns:
        Dataframe with added lat and lng columns
    """
    keys = [make_key(b, s) for b, s in zip(df[block_col], df[street_col])]
    lats, lngs = [], []
    
    for key in keys:
        info = lookup.get(key, {"lat": None, "lng": None})
        lats.append(info.get("lat"))
        lngs.append(info.get("lng"))
    
    df_out = df.copy()
    df_out["lat"] = lats
    df_out["lng"] = lngs
    return df_out


def main():
    """
    Main function to process training and test datasets with geocoding.
    """
    os.environ["GOOGLE_MAPS_API_KEY"] = "AIzaSyAuHZ8DLJ7Qb3gPhsq92VMzcrthsyHkTqI"
    api_key = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not api_key:
        print("Error: GOOGLE_MAPS_API_KEY environment variable not set")
        return
    
    # File paths
    train_path = "../data/train_data_eda.csv"
    test_path = "../data/test_data_eda.csv"
    out_train_path = "train_with_loc.csv"
    out_test_path = "test_with_loc.csv"
    
    try:
        # Read datasets
        print("Reading datasets...")
        df_train, block_train, street_train = read_with_cols(train_path)
        df_test, block_test, street_test = read_with_cols(test_path)
        
        # Build geocoding lookup
        print("Building geocoding lookup...")
        lookup = build_lookup(df_train, block_train, street_train, 
                            df_test, block_test, street_test, api_key)
        
        # Apply lookup to datasets
        print("Applying geocoding to datasets...")
        df_train_out = apply_lookup(df_train, block_train, street_train, lookup)
        df_test_out = apply_lookup(df_test, block_test, street_test, lookup)
        
        # Save results
        print("Saving results...")
        df_train_out.to_csv(out_train_path, index=False)
        df_test_out.to_csv(out_test_path, index=False)
        
        print(f"Geocoding complete! Results saved to:")
        print(f"  - {out_train_path}")
        print(f"  - {out_test_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        return


if __name__ == "__main__":
    main()
