import os
import time
import io
import json
import glob
import math
import requests
import bentoml
import mlflow
import sklearn
import numpy as np
import constants as c
import pandas as pd
import streamlit as st
import pyarrow as pa
import pyarrow.parquet as pq
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as ex
import plotly.graph_objects as go
import pyparsing as pp
from statsmodels.tsa.stattools import adfuller
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import SMOTENC
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf
from datetime import datetime
from celery.result import AsyncResult
# import pendulum
import constants as c
from datetime import datetime, timedelta
import sqlalchemy
from pymongo import MongoClient
import boto3
from google.cloud import storage
from azure.storage.blob import BlobServiceClient
from bs4 import BeautifulSoup
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
# import gspread
from oauth2client.service_account import ServiceAccountCredentials
import tempfile
mlflow.set_tracking_uri("http://172.17.0.1:5000")
from typing import Union, Dict, List , Optional
from bs4 import BeautifulSoup, FeatureNotFound
from urllib.parse import urlparse
from requests.exceptions import RequestException, Timeout, SSLError, ConnectionError, HTTPError
import time
import pymongo

"""
All Database Related Fuctionality
"""

@st.cache_data
def validate_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Comprehensively validate and clean a DataFrame, handling various edge cases and data types.
    
    Args:
        df (pd.DataFrame): Input DataFrame to clean and validate
        
    Returns:
        tuple[pd.DataFrame, list]: Cleaned DataFrame and list of cleaning operations performed
    """
    metadata = []
    try:
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Basic validation
        if df.empty:
            raise ValueError("DataFrame is empty")
        
        # Clean column names
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace(r'[^\w\s]', '_', regex=True)
        df.columns = df.columns.str.lower()
        metadata.append("Standardized column names")
        
        # # Handle duplicate column names
        # df = df.loc[:, ~df.columns.duplicated()]
        # metadata.append("Handled duplicate column names")
        
        # Clean string whitespace and convert empty strings to NaN
        for column in df.select_dtypes(include=['object']).columns:
            df[column] = df[column].str.strip().replace('', pd.NA)
        metadata.append("Cleaned string whitespace and converted empty strings to NaN")
        
        
        # Basic data type conversion
        for column in df.columns:
            series = df[column]
            if series.dtype == 'object':
                # Attempt to convert to datetime if possible
                if is_datetime_candidate(series):
                    df[column] = convert_to_datetime(series)
                    metadata.append(f"Converted {column} to datetime")
        
        return df, metadata
        
    except Exception as e:
        st.error(f"Error in data validation: {str(e)}")
        return df, metadata
    

def is_datetime_candidate(series: pd.Series) -> bool:
    if series.dtype == 'datetime64[ns]':
        return True
    if series.dtype == 'object':
        try:
            pd.to_datetime(series)
            return True
        except (ValueError, TypeError):
            return False
    return False

def convert_to_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors='coerce')
    except Exception as e:
        st.warning(f"Datetime conversion failed for {series.name}: {str(e)}")
        return series




def create_parquet(df: pd.DataFrame, file_name: str) -> bool:
    """
    Converts DataFrame to parquet format after cleaning and validation.
    
    Args:
        df (pd.DataFrame): DataFrame to convert
        file_name (str): Name for the parquet file
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        st.toast(f"Initiated process to add {file_name} to Database")
        
        # Clean and validate data
        df, cleaning_metadata = validate_and_clean_data(df)
        
        file_name = file_name.split(".")[0]
        if os.path.exists(c.DEFAULT_STORAGE.format(file=file_name)) or len(df) == 0:
            st.error(f"File already exists or data is empty: {file_name}")
            return False
            
        # Save to parquet
        df.to_parquet(c.DEFAULT_STORAGE.format(file=file_name), index=False)
        
        # Create metadata with cleaning information
        create_metadata(file_name=file_name)
        modify_metadata(file_name=file_name, new_process=cleaning_metadata)

        # Clear Streamlit data cache so any cached listings (e.g. files_details)
        # pick up the newly created file immediately across pages.
        try:
            st.cache_data.clear()
        except Exception:
            # If clear is unavailable for some Streamlit versions, ignore silently
            pass

        st.success(f"Successfully saved cleaned data to Database")
        return True
        
    except Exception as e:
        st.error(f"Error saving parquet file: {str(e)}")
        return False




def update_parquet(df: pd.DataFrame, file_name: str):
    """
    Updates the existing parquet file with new data.

    Args:
        df (pd.DataFrame): DataFrame containing the data to update.
        file_name (str): Name of the parquet file to update.
    """
    try:
        st.toast(f"Updating Database Table: {file_name}")
        file_path = c.DEFAULT_STORAGE.format(file=file_name)
        
        # Check if the file exists
        if not os.path.exists(file_path):
            st.error(f"File {file_name} does not exist.")
            return
        
        # Update the parquet file
        df.to_parquet(file_path, index=False)

        # Clear Streamlit data cache so downstream pages see the updated file right away
        try:
            st.cache_data.clear()
        except Exception:
            pass

        st.success(f"Successfully updated {file_name}")
    except Exception as e:
        st.error(f"Failed to update parquet file: {e}")



@st.cache_data
def read_parquet(file_name: str) -> pd.DataFrame:
    """
    Reads a parquet file and returns it as a DataFrame.

    Args:
        file_name (str): Name of the parquet file to read.

    Returns:
        pd.DataFrame: DataFrame containing the data from the parquet file.
    """
    try:
        file_path = c.DEFAULT_STORAGE.format(file=file_name)
        # st.write(file_path)
        # Check if the file exists
        if not os.path.exists(file_path):
            st.error(f"File {file_name} does not exist.")
            return pd.DataFrame()
        
        result_df = pd.read_parquet(file_path)
        # st.success(f"Successfully read {file_name}")
        return result_df
    except Exception as e:
        st.error(f"Failed to read parquet file: {e}")
        return pd.DataFrame()


@st.cache_data
def files_details() -> list:
    """
    Retrieves a list of all parquet files in the default storage directory.

    Returns:
        list: List of file names without extensions.
    """
    try:
        file_list = []
        files = glob.glob(c.DEFAULT_STORAGE.format(file="*"))   
        for file in files:
            file_name = os.path.basename(file).split(".")[0]
            file_list.append(file_name)
        
        # st.success("Successfully retrieved file details")
        return file_list
    except Exception as e:
        st.error(f"Failed to retrieve file details: {e}")
        return []

def read_file(filename):
    """
    Reads a dataset from Parquet format by default.
    Supports fallback to CSV or JSON if needed.
    """
    from pathlib import Path
    file_path = Path(c.DEFAULT_STORAGE.format(file=filename))

    # Automatically add .parquet if the user selected a name without extension
    if not file_path.suffix:
        file_path = file_path.with_suffix(".parquet")

    if file_path.exists():
        if file_path.suffix == ".parquet":
            return pd.read_parquet(file_path)
        elif file_path.suffix == ".csv":
            return pd.read_csv(file_path)
        elif file_path.suffix == ".json":
            return pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    else:
        raise FileNotFoundError(f"File not found: {file_path}")

"""
All Related to Metadata
"""
@st.cache_data
def create_metadata(file_name: str):
    """
    Create metadata for the given file.
    
    Args:
        file_name (str): Name of the file for which metadata is created
    """
    try:
        st.toast(f"Initialized Metadata for {file_name}")
        metadata = {
            'fileName': file_name,
            'timeCreated': str(datetime.now().replace(microsecond=0)),
            'timeModified': str(datetime.now().replace(microsecond=0)),
            'process': []
        }
        file_path = c.DEFAULT_METADATA.format(file=file_name)

        with open(file_path, "w") as json_file:
            json.dump(metadata, json_file)
        
        st.success("Metadata created Successfully")
    except Exception as e:
        st.error(f"Couldn't create Metadata. Error: {e}")


@st.cache_data
def modify_metadata(file_name: str, new_process: list) -> bool:
    """
    Modify metadata to include new processes.
    
    Args:
        file_name (str): Name of the file whose metadata is modified
        new_process (list): List of new processes to add to metadata
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        st.toast("Updating metadata")
        file_path = c.DEFAULT_METADATA.format(file=file_name)
        with open(file_path, 'r') as config_file:
            config = json.load(config_file)
        config['timeModified'] = str(datetime.now().replace(microsecond=0))
        for process in new_process:
            config['process'].append(process)
        with open(file_path, "w") as json_file:
            json.dump(config, json_file)
        st.toast("Metadata updated Successfully")
        return True
    except Exception as e:
        st.error(f"Couldn't Modify Metadata. Error: {e}")
        return False


# scheduling part part 
def get_scheduling_parameters():
    selected_date = st.date_input("Select the date")
    selected_time = st.time_input("Select the time")
    frequency = st.selectbox("Select the frequency", ["Hourly", "Daily", "Weekly", "Monthly", "Yearly"])
    periods = st.number_input("Number of times to retrain", min_value=1, max_value=8, value=1)
    rolling_checkbox = st.checkbox("Start_time:")
    return selected_date, selected_time, frequency, periods, rolling_checkbox

# ALL  data import techniques methods 
# Database Connection

@st.cache_resource 
def test_sql_connection(connection_string: str) -> Union[sqlalchemy.engine.Engine, None]:
    """
    Test connection to an SQL database using the provided connection string.
    
    Args:
        connection_string (str): SQL database connection string
        
    Returns:
        Union[sqlalchemy.engine.Engine, None]: SQLAlchemy engine if connection successful, None otherwise
    """
    try:
        # Create engine
        engine = sqlalchemy.create_engine(connection_string)
        
        # Test connection
        with engine.connect() as connection:
            # Try to execute a simple query
            connection.execute(sqlalchemy.text("SELECT 1"))
            
        st.success("✅ SQL database connection successful!")
        return engine
        
    except sqlalchemy.exc.SQLAlchemyError as e:
        st.error(f"❌ SQL database connection failed: {str(e)}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error during SQL connection: {str(e)}")
        return None

@st.cache_resource 
def test_nosql_connection(connection_string: str) -> Union[MongoClient, None]:
    """
    Test connection to a NoSQL (MongoDB) database using the provided connection string.
    
    Args:
        connection_string (str): MongoDB connection string
        
    Returns:
        Union[MongoClient, None]: MongoDB client if connection successful, None otherwise
    """
    try:
        # Create client
        client = MongoClient(connection_string)
        
        # Test connection by getting server info
        client.server_info()
        
        st.success("✅ NoSQL database connection successful!")
        return client
        
    except pymongo.errors.ServerSelectionTimeoutError as e:
        st.error(f"❌ NoSQL database connection failed: Could not connect to server - {str(e)}")
        return None
    except pymongo.errors.ConnectionFailure as e:
        st.error(f"❌ NoSQL database connection failed: Connection error - {str(e)}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error during NoSQL connection: {str(e)}")
        return None


@st.cache_data
def fetch_data_from_sql_database(_connectionstring: str, query: str) -> pd.DataFrame:
    """
    Fetch data from an SQL database using a connection string and SQL query.
    
    Args:
        _connectionstring (str): SQL database connection string (prefixed with underscore to prevent caching)
        query (str): SQL query to execute
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        # Create engine
        engine = sqlalchemy.create_engine(_connectionstring)
        
        # Use the engine connection to execute the query
        with engine.connect() as connection:
            df = pd.read_sql(sqlalchemy.text(query), connection)
            
        st.success("Successfully fetched data from SQL database")
        return df
    except sqlalchemy.exc.SQLAlchemyError as e:
        st.error(f"Failed to fetch data from SQL database: {str(e)}")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Unexpected error during data fetch: {str(e)}")
        return pd.DataFrame()


@st.cache_data
def fetch_data_from_nosql_database(connection_string: str, command: str) -> pd.DataFrame:
    """
    Fetch data from a NoSQL database using a connection string and command.
    
    Args:
        connection_string (str): NoSQL database connection string
        command (str): NoSQL command to execute
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        client = MongoClient(connection_string)
        db = client.get_default_database()
        collection = db.get_collection(command.split()[0])  # Assuming command starts with collection name
        data = list(collection.find())
        df = pd.DataFrame(data)
        st.success("Successfully fetched data from NoSQL database")
        return df
    except Exception as e:
        st.error(f"Failed to fetch data from NoSQL database: {e}")
        return pd.DataFrame()



@st.cache_data(show_spinner=False)
def fetch_api_data(
    endpoint: str,
    method: str = "GET",
    headers: Optional[Dict] = None,
    params: Optional[Dict] = None,
    data: Optional[Dict] = None,
    auth_type: str = "none",
    auth_key: Optional[str] = None,
    timeout: int = 10
) -> Union[Dict, List, None]:
    """
    Generalized API fetcher supporting multiple authentication methods and request types
    """
    try:
        # Validate URL
        parsed_url = urlparse(endpoint)
        if not all([parsed_url.scheme, parsed_url.netloc]):
            raise ValueError("Invalid URL format")

        # Prepare authentication
        auth_headers = {}
        auth_params = {}
        
        if auth_key:
            if auth_type == "header":
                auth_headers = {"Authorization": f"Bearer {auth_key}"}
            elif auth_type == "query":
                auth_params = {"api_key": auth_key}
            elif auth_type == "basic":
                auth_headers = {"Authorization": f"Basic {auth_key}"}

        # Merge with user-provided headers/params
        final_headers = {**auth_headers, **(headers or {})}
        final_params = {**auth_params, **(params or {})}

        # Make request
        response = requests.request(
            method=method.upper(),
            url=endpoint,
            headers=final_headers,
            params=final_params,
            json=data,
            timeout=timeout
        )

        # Handle response
        response.raise_for_status()
        
        if not response.content:
            return None

        return response.json()

    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {str(e)}")
    except ValueError as e:
        st.error(f"Data processing error: {str(e)}")
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
    
    return None



@st.cache_data
def json_loads(data: str) -> Union[Dict, List]:
    """Safe JSON parsing with error handling"""
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {str(e)}")

@st.cache_data
def fetch_data_from_cloud(provider: str, bucket_name: str, file_key: str) -> pd.DataFrame:
    """
    Fetch data from cloud storage (AWS, Azure, Google Cloud).
    
    Args:
        provider (str): Cloud provider name (AWS, Azure, Google Cloud)
        bucket_name (str): Name of the cloud storage bucket
        file_key (str): Key or path to the file in the bucket
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        if provider == "AWS":
            s3 = boto3.client('s3')
            obj = s3.get_object(Bucket=bucket_name, Key=file_key)
            df = pd.read_csv(obj['Body'])
        elif provider == "Azure":
            blob_service_client = BlobServiceClient.from_connection_string(c.AZURE_CONNECTION_STRING)
            blob_client = blob_service_client.get_blob_client(container=bucket_name, blob=file_key)
            stream = blob_client.download_blob().readall()
            df = pd.read_csv(pd.compat.StringIO(stream.decode('utf-8')))
        elif provider == "Google Cloud":
            client = storage.Client()
            bucket = client.get_bucket(bucket_name)
            blob = bucket.blob(file_key)
            data = blob.download_as_string()
            df = pd.read_csv(pd.compat.StringIO(data.decode('utf-8')))
        else:
            raise ValueError("Unsupported cloud provider")
        
        st.success(f"Successfully fetched data from {provider} cloud storage")
        return df
    except Exception as e:
        st.error(f"Failed to fetch data from cloud storage: {e}")
        return pd.DataFrame()


@st.cache_data
def fetch_data_from_ftp(ftp_url: str, username: str, password: str) -> pd.DataFrame:
    """
    Fetch data from an FTP server.
    
    Args:
        ftp_url (str): URL of the FTP server
        username (str): Username for FTP authentication
        password (str): Password for FTP authentication
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        from ftplib import FTP
        ftp = FTP(ftp_url)
        ftp.login(user=username, passwd=password)
        files = ftp.nlst()
        # Assuming the first file is the target file
        target_file = files[0]
        with open(target_file, 'wb') as f:
            ftp.retrbinary(f'RETR {target_file}', f.write)
        df = pd.read_csv(target_file)
        os.remove(target_file)  # Clean up the downloaded file
        st.success("Successfully fetched data from FTP server")
        return df
    except Exception as e:
        st.error(f"Failed to fetch data from FTP server: {e}")
        return pd.DataFrame()


@st.cache_data
def fetch_data_from_google_sheets(sheet_url: str, credentials: dict = None) -> pd.DataFrame:
    """
    Fetch data from a Google Sheets document.
    
    Args:
        sheet_url (str): URL of the Google Sheets document
        credentials (dict, optional): Credentials for accessing private sheets
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        if credentials:
            # Use provided credentials for private sheets
            scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
            creds = ServiceAccountCredentials.from_json_keyfile_dict(credentials, scope)
            client = gspread.authorize(creds)
        else:
            # Attempt to access public sheet
            client = gspread.Client(None)
        
        sheet = client.open_by_url(sheet_url).sheet1
        data = sheet.get_all_records()      
        df = pd.DataFrame(data)
        st.success("Successfully fetched data from Google Sheets")
        return df
    except Exception as e:
        st.error(f"Failed to fetch data from Google Sheets: {e}")
        return pd.DataFrame()



# @st.cache_data
# def fetch_kaggle_dataset(dataset_url: str) -> pd.DataFrame:
#     """
#     Fetch dataset from Kaggle using the Kaggle API.
    
#     Args:
#         dataset_url (str): Kaggle dataset URL
        
#     Returns:
#         pd.DataFrame: DataFrame containing the dataset
#     """
#     try:
#         # Validate Kaggle URL
#         if "kaggle.com/datasets" not in dataset_url:
#             raise ValueError("Invalid Kaggle URL. Please provide a valid Kaggle dataset URL.")
        
#         # Extract username and dataset name from URL
#         parts = dataset_url.strip('/').split('/')
#         if len(parts) < 6:
#             raise ValueError("Invalid Kaggle URL format")
        
#         username = parts[-2]
#         dataset_name = parts[-1].split('?')[0]
        
#         # Check for Kaggle credentials
#         kaggle_dir = os.path.expanduser('~/.kaggle')
#         if not os.path.exists(os.path.join(kaggle_dir, 'kaggle.json')):
#             raise ValueError("Kaggle API credentials not found. Please configure your credentials first.")
        
        
#         # Initialize and authenticate
#         api = KaggleApi()
#         api.authenticate()
        
#         # Create temporary directory
#         with tempfile.TemporaryDirectory() as tmp_dir:
#             # Download dataset
#             st.info(f"Downloading dataset: {username}/{dataset_name}")
#             api.dataset_download_files(
#                 f"{username}/{dataset_name}",
#                 path=tmp_dir,
#                 unzip=True
#             )
            
#             # Find all data files
#             data_files = []
#             for ext in ['.csv', '.xlsx', '.xls', '.json', '.parquet']:
#                 data_files.extend(glob.glob(os.path.join(tmp_dir, f"*{ext}")))
            
#             if not data_files:
#                 raise ValueError("No supported data files found in the dataset")
            
#             # If multiple files, let user select one
#             if len(data_files) > 1:
#                 file_path = st.selectbox(
#                     "Multiple files found. Please select one:",
#                     data_files,
#                     format_func=lambda x: os.path.basename(x)
#                 )
#             else:
#                 file_path = data_files[0]
            
#             # Read the file based on its extension
#             ext = os.path.splitext(file_path)[1].lower()
#             if ext == '.csv':
#                 df = pd.read_csv(file_path)
#             elif ext in ['.xlsx', '.xls']:
#                 df = pd.read_excel(file_path)
#             elif ext == '.json':
#                 df = pd.read_json(file_path)
#             elif ext == '.parquet':
#                 df = pd.read_parquet(file_path)
#             else:
#                 raise ValueError(f"Unsupported file format: {ext}")
            
#             return df
            
#     except Exception as e:
#         st.error(f"Failed to fetch Kaggle dataset: {str(e)}")
#         return pd.DataFrame()




@st.cache_data
def fetch_data_from_iot_device(device_id: str) -> pd.DataFrame:
    """
    Fetch data from an IoT device.
    
    Args:
        device_id (str): ID of the IoT device
        
    Returns:
        pd.DataFrame: DataFrame containing the fetched data
    """
    try:
        # Placeholder for actual IoT data fetching logic
        # This could involve connecting to an IoT platform or database
        st.success("Successfully fetched data from IoT device")
        return pd.DataFrame()  # Replace with actual data fetching logic
    except Exception as e:
        st.error(f"Failed to fetch data from IoT device: {e}")
        return pd.DataFrame()




"""
Streamlit Sessions
"""
# def faclon_logo():
#     st.markdown(
#         """
#         <style>
#             */Sidebar background color */
#             [data-testid="stSidebar"] {
#                     background-color: #2f55d4 !important;
#             }

#             /* Sidebar nav padding and position */
#             [data-testid="stSidebarNav"] {
#                 padding-top: 20px;
#                 position: relative;
#             }
#             [data-testid="stSidebarNav"] {
#                 # background-image: url(https://img.icons8.com/?size=100&id=62903&format=png&color=000000);
#                 background-repeat: no-repeat;
#                 padding-top: 10px;
#                 background-position: 26px 30px;
#                 background-size: 13%;
#                 position: relative; /* Add this line */
            
#             }

#             [data-testid="stSidebarNav"]::after {
#                 content: " ";
#                 display: block;
#                 width: calc(100% - 40px); /* Reduce width by 40px total (20px from each side) */
#                 height: 1px; /* Thickness of the line */
#                 background-color: white; /* Color of the line */
#                 position: absolute;
#                 top: -2px; /* Adjust this value based on the position of the text and desired gap */
#                 left: 20px; /* Add left offset to move the line 20px from the left edge */
#             }
        
#             [data-testid="stSidebarNav"]::before {
#                 # background-image: url(https://img.icons8.com/?size=100&id=62903&format=png&color=000000);
#                 background-repeat: no-repeat;
#                 content: "AI Workbench";
#                 font-size: 40px;
#                 color: white; /* Set text color to white */
#                 position: absolute;
#                 top: -70px;
#                 right: 70px;
#             }

#             .st-emotion-cache-pkbazv{
#                 color: black;
#             }

#             .st-emotion-cache-vk3wp9{
#                 background: #2f55d4;
#             }

#             .st-emotion-cache-17lntkn{
#                 color: white;
#             }

#             .st-emotion-cache-z5fcl4 {
#                 padding: 2rem 2.5rem 10rem;
#             }

#             .st-emotion-cache-164nlkn::after {
#                 content: "Made with ❤️ by Shivam Chaurasia";
#                 display: block;
#                 position: absolute;
#                 bottom: 0;  
#                 left: 92%; 
#                 color: black; 
#                 font-size: 14px; 
#                 transform: translateX(-50%);  
#                 padding: 10px 0;
#                 text-align: center;
#                 background-color: #00000;
#                 width: 100%;
#             }

#             # header[data-testid="stHeader"]{
#             #     display: none;
#             # }
#         </style>
#         """,
#         unsafe_allow_html=True,
#     )

def faclon_logo():
    st.markdown(
        """
        <style>
            /* Sidebar background color */
            [data-testid="stSidebar"] {
                background-color: #e2e6e1    !important;
            }

            /* Sidebar nav padding and position */
            [data-testid="stSidebarNav"] {
                padding-top: 20px;
                position: relative;
            }

            /* Top heading with icon and text */
            [data-testid="stSidebarNav"]::before {
                content: "";
                display: block;
                background-image: url('https://img.icons8.com/ios-filled/50/ffffff/artificial-intelligence.png'); /* white icon */
                background-repeat: no-repeat;
                background-size:  35px 35px;
                height: 40px;
                width: 30px;
                position: absolute;
                top: 20px;
                left: 30px;
            }
            [data-testid="stSidebarNav"]::before {
                content: " ";
                display: block;
                width: calc(100% - 40px); /* Reduce width by 40px total (20px from each side) */
                height: 2px; /* Thickness of the line */
                background-color: black; /* Color of the line */
                position: absolute;
                top: -5px; /* Adjust this value based on the position of the text and desired gap */
                left: 20px; /* Add left offset to move the line 20px from the left edge */
            }

            [data-testid="stSidebarNav"]::after {
                content: "AI Workbench";
                font-size: 30px;
                font-weight: bold;
                color: black;
                position: absolute;
                top: -60px;
                left: 70px;
            }

            /* Optional bottom footer */
            .st-emotion-cache-164nlkn::after {
                content: "Made with ❤️ by Shivam Chaurasia";
                display: block;
                position: absolute;
                bottom: 0;  
                left: 50%; 
                color: white; 
                font-size: 14px; 
                transform: translateX(-50%);  
                padding: 10px 0;
                text-align: center;
                width: 100%;
            }

        </style>
        """,
        unsafe_allow_html=True,
    )


def delete_pages_sessions(key=None):
    """deletes pages session except the key value

    Args:
        key (_type_, optional): _description_. Defaults to None.
    """

    existing_session = st.session_state
    to_delete = []

    for session in st.session_state.keys():
        if session.startswith(key):
            continue
        to_delete.append(session)

    for delete in to_delete:
        del st.session_state[delete]

    print(to_delete,st.session_state)

def delete_in_page_session():
    """deletes all the sessions if called
    """

    st.session_state.clear()




"""
Storage
"""
@st.cache_data  
def determine_categorial_columns(df,threshold):

    """Determines Category based on value counts

    Args:
        df (DataFrame): Data to find columns
        threshold (int): Ideally 5% cause 5% 0f 1000 is 50

    Returns:
        _type_: list
    """
    column_name = []
    for column in df.columns:
        if len(df[column].value_counts())/len(df) < threshold and len(df[column].value_counts()) > 1 and len(df[column].value_counts()) <= 30:
            column_name.append(column)
    return column_name



@st.cache_data
def get_table(df,tab0_categories):
    tab0_info = []
    for column in df.columns:
        information = {
        "Column Name": column,
        "dtype": df[column].dtype,
        "Count": df[column].count(),
        "Null Values %": df[column].isnull().mean().round(1) * 100,
        "Categorical": "Yes" if column in tab0_categories else "No"
        }
        tab0_info.append(information)

    return tab0_info 

@st.cache_data
def concatinator(storage_concat):
    concat_df = pd.DataFrame()

    for concat_files in storage_concat:

        concat_df = pd.concat([concat_df,read_parquet(concat_files)])

    return concat_df

@st.cache_data
def get_merged_df(df1,df2,left_columns,right_columns,how):
    merge_df = pd.merge(df1,df2,
                    left_on=left_columns,right_on=right_columns,
                    how=how)

    return merge_df

@st.cache_data
def resampler(df,frequency,key,aggregation_mode):

    return df.resample(f'{frequency}{key}').agg(aggregation_mode)


def perform_individual_null_operation(df,agg_df):
    metadata = []
    for i in range(0,len(agg_df)):
        column = agg_df['Column'].iloc[i]
        method = agg_df['Aggregation'].iloc[i]
        key = agg_df['Key'].iloc[i]

        if key=="numeric":
            if method=='ffill' or method=='bfill':
                df[column] = df[column].fillna(method=f'{method}')
                metadata.append(f"df['{column}'].fillna(method='{method}')")
            elif method=='0':
                df[column] = df[column].fillna(0)
                metadata.append(f"df['{column}'].fillna(0)")
            elif method == 'Mean':
                df[column].fillna(df[column].mean(), inplace=True)
                metadata.append(f"df['{column}'].fillna(df['{column}'].mean())")
            elif method == 'Median':
                df[column].fillna(df[column].median(), inplace=True)
                metadata.append(f"df['{column}'].fillna(df['{column}'].median())")
            elif method == 'Min':
                df[column].fillna(df[column].min(), inplace=True)
                metadata.append(f"df['{column}'].fillna(df['{column}'].min())")
            elif method == 'Max':
                df[column].fillna(df[column].max(), inplace=True)
                metadata.append(f"df['{column}'].fillna(df['{column}'].max())")
        else:
            if method=='ffill' or method=='bfill':
                df[column] = df[column].fillna(method=f'{method}')
                metadata.append(f"df['{column}'].fillna(method='{method}')")
            elif method=='Max Frequency':
                df[column].fillna(df[column].value_counts().idxmax(),inplace=True)
                metadata.append(f"df['{column}'].fillna(df[{column}].value_counts().idxmax())")
            elif method=='Min Frequency':
                df[column].fillna(df[column].value_counts().idxmin(),inplace=True)
                metadata.append(f"df['{column}'].fillna(df[{column}].value_counts().idxmin())")
    
    return df,metadata

"""
Data Preprocessing
"""

@st.cache_data
def get_trigonometric_value(df_col, function):
    
    if function == 'sin':
        return np.sin(df_col)
    elif function == 'cos':
        return np.cos(df_col)
    elif function == 'tan':
        return np.tan(df_col)
    elif function == 'arcsin':
        return np.arcsin(df_col)
    elif function == 'arccos':
        return np.arccos(df_col)
    elif function == 'arctan':
        return np.arctan(df_col)
    elif function == 'sinh':
        return np.sinh(df_col)
    elif function == 'cosh':
        return np.cosh(df_col)
    elif function == 'tanh':
        return np.tanh(df_col)
    else:
        return df_col

# Basic charts
@st.cache_data
def basic_charts(df ,selected_col ):
    if selected_col:
        # Histogram + KDE Plowt
        st.markdown("### 📊 Distribution & Centrality Visualization")
        fig, ax = plt.subplots(figsize=(8,2))
        sns.histplot(df[selected_col], kde=True, ax=ax, color='skyblue')
        ax.set_title(f'Distribution & KDE of {selected_col}')
        st.pyplot(fig)

        # Box Plot - for outliers and variability
        st.markdown("### 🧰 Box Plot (Variability & Outliers)")
        fig, ax = plt.subplots(figsize=(8,2))
        sns.boxplot(x=df[selected_col], ax=ax, color='orange')
        ax.set_title(f'Boxplot of {selected_col}')
        st.pyplot(fig)

        # Pair Plot (only if fewer than 6 numeric cols to avoid clutter)
        if len(selected_col) <= 8:
            st.markdown("### 🔄 Pair Plot (Linearity & Relationships)")
            fig = sns.pairplot(df)
            st.pyplot(fig)

    else:
        st.warning("No numeric columns found in the dataset.")


@st.cache_data
def get_outliers(df, col, method):
    """ To determine whether a given column (col) contains outliers, two methods are used (the Interquartile Range (IQR) method and the Z-Score method).
    IQR(Interquartile Range) calculates 75th percentile (Q3) and the 25th percentile (Q1) of the data and then subtract it and then find upper and lower bound
    In Z-Score we calculate mean and standard deviation of the selected column and then use the formula(x-mean/std) to detect the outliers 
    Args:
        df (_type_): _description_
        col (_type_): _description_
        method (_type_): _description_

    Raises:
        ValueError: _description_

    Returns:
        _type_: pd.DataFrame()
    """

    if method == 'Inter Quantile Range':
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    elif method == "Z-Score":
        mean = df[col].mean()
        std = df[col].std()
        z_scores = (df[col] - mean) / std
        df['Z-score'] = z_scores
        df_outliers = df[abs(z_scores) > 3]
    else:
        st.write("Select a valid outlier detection method ('IQR' or 'Z-score').")
    return df_outliers



@st.cache_data
def plot_outlier_graphs(outlier_df, col, method):
    fig = ex.box(outlier_df, x=col , points = 'outliers' , title='Box Plot to visualize Outliers' ,  template='plotly_dark' )
    return fig


@st.cache_data
def drop_outliers(df, outlier_df):
    """
Removes rows from the input DataFrame 'df' based on the indices provided in 'outlier_df'.

Parameters:
- df (DataFrame): The input DataFrame from which outliers will be removed.
- outlier_df (DataFrame): A DataFrame containing the indices of outliers to be removed.

Returns:
- DataFrame: A new DataFrame with the outliers removed.
"""
    df_new = df.drop(outlier_df.index)
    return df_new


@st.cache_data
def get_imbalance_cols(df):
    """The function get_imbalance_cols takes a DataFrame df and returns a list of columns with low cardinality, indicating imbalance column, using a default threshold of 10% of the DataFrame length
    Args:
        df (_type_): _description_

    Returns:
        _type_: List of imbalance column 
    """
    imb_col_lst = []
    cat_columns = df.select_dtypes(include="object").columns

    for col in cat_columns:
        unique_count = len(df[col].unique())
        if unique_count <= c.CARDINALITY_THRESHOLD:
    
            imb_col_lst.append(col)

    return imb_col_lst




    
@st.cache_data
def plot_imbalance_piechart(df, col):
    """
    Generate a pie chart to visualize data imbalance in a specified DataFrame column.

    Parameters:
        df (DataFrame): The DataFrame containing the data to be visualized.
        col (str): The name of the column to analyze for data imbalance.

    Returns:
        plotly.graph_objs.Figure: A Plotly figure representing the pie chart.
    """
    fig = ex.pie(
        values=df[col].value_counts(),
        names=[f"{x[:8]}..." if len(x) > 11 else x for x in df[col].value_counts().keys()]
    )
    fig.update_traces(textinfo='percent+label')
    fig.update_layout(legend=dict(orientation='h', x=0, y=1.15), margin=dict(l=0, r=0, b=0, t=30))
    
    return fig



@st.cache_data
def smote_resampling(df, target_column):
    """
    Perform Synthetic Minority Over-sampling Technique for Nominal and Continuous (SMOTENC) resampling.

    Parameters:
        df (pd.DataFrame): The input DataFrame containing the data.
        target_column (str): The target column name for resampling.

    Returns:
        pd.DataFrame: A resampled DataFrame with balanced classes.
    """
    smote_df = df.copy().dropna()
    X = smote_df.drop([target_column], axis=1)
    y = smote_df[target_column]

    # Identify categorical features
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    smote_nc = SMOTENC(categorical_features=categorical_features, random_state=10)
    X_resampled, y_resampled = smote_nc.fit_resample(X, y)
    
    resampled_df = pd.concat([pd.DataFrame(y_resampled, columns=[target_column]), pd.DataFrame(X_resampled, columns=X.columns)], axis=1)
    
    return resampled_df



@st.cache_data
def over_under_sampling(df, advance_df, col):
    """By taking the data from advance_df that the user has provided, checks if oversampling (replacement = True) or 
    under-sampling (replacement = False) is needed based on sample size (use resample method of sklearn with the 
    replacement attribute) and then concatenates the resampled data with the remaining data to balance the classes.

    Args:
        df (pd.DataFrame): The original DataFrame.
        advance_df (pd.DataFrame): A DataFrame containing user input.
        col (str): The column to perform oversampling/undersampling on.

    Returns:
        pd.DataFrame: A DataFrame with balanced classes.
        list: Metadata information on the operations performed.
    """
    metadata = []  # Initialize metadata list to store information about operations
    resampled_samples = pd.DataFrame()  # Initialize the variable before the loop
    
    for index, row in advance_df.iterrows():
        class_name = None  # Initialize with a default value
        no_of_samples = 0  # Initialize with a default value
        
        if row['Select'] and row['No_of_Samples']:
            class_name = row['ClassName']
            no_of_samples = int(row['No_of_Samples'])
            
        if class_name is not None and no_of_samples > 0:
            class_samples = df[df[col] == class_name]
            remaining_df = df[df[col] != class_name]
            # metadata.append(f'class_samples = df[df["{col}"] == "{class_name}"]') 
            # metadata.append(f'remaining_df = df[df["{col}"] != "{class_name}"]') 

            if no_of_samples > class_samples.shape[0]:
                st.info("Please click the replacement button as the sample size is greater than the class count")
                if row['Replacement']:
                    resampled_samples = resample(class_samples, n_samples=no_of_samples, replace=True, random_state=10)
                    # metadata.append(f"resample({class_samples}, n_samples={no_of_samples}, replace=True, random_state=10)")
            elif no_of_samples < class_samples.shape[0]:
                resampled_samples = resample(class_samples, n_samples=no_of_samples, replace=False, random_state=10)
                # metadata.append(f"resample({class_samples}, n_samples={no_of_samples}, replace=False, random_state=10)")    
            else:
                print("Enter the data in advance_df")
            
            concatenated_df = pd.concat([remaining_df, resampled_samples])
            metadata.append(f'df = pd.concat([df[df["{col}"] != "{class_name}"], resample(df[df["{col}"] == "{class_name}"], n_samples={no_of_samples}, replace=True, random_state=10)])')
    return concatenated_df, metadata 



@st.cache_data
def perform_aggregation_Column(df, agg_df, group_by_col):
    """
    Perform column-wise aggregation on a DataFrame.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        agg_df (pd.DataFrame): A DataFrame specifying columns and aggregation functions.
        group_by_col (str): The column to group by.

    Returns:
        pd.DataFrame: The result of aggregation with renamed columns.
    """
    metadata = []
    agg_mapping = dict(zip(agg_df['Agg Column'], agg_df['Aggregation function']))
    grouped_df = df.groupby(group_by_col).agg(agg_mapping).reset_index()
    grouped_df.to_parquet("Test.parquet")
    new_column_names = [f"{col}_{agg}" for col, agg in grouped_df.columns]
    grouped_df.columns = new_column_names
    metadata.append(f"df = df.groupby('{group_by_col}').agg({dict(zip(agg_df['Agg Column'], agg_df['Aggregation function']))}).reset_index() ; df.columns = {new_column_names}")   
    return grouped_df , metadata 

    

@st.cache_data
def groupby_and_aggregate_DataFrame(combined_df , agg_func , df_col):
    """
    Group and aggregate a DataFrame based on a specific column.

    Parameters:
        df (pd.DataFrame): The input DataFrame to be grouped and aggregated.
        agg_func (dict): A dictionary specifying aggregation functions for each column.
        df_col (str): The column name to group the DataFrame by.

    Returns:
        pd.DataFrame: The grouped and aggregated DataFrame.
    """
    
    grouped_df = combined_df.groupby(df_col).agg(agg_func)
    return grouped_df
   
# filtering 

@st.cache_data
def apply_filter_condition(df ,user_input, condition_dict):
    """
     Evaluate a user-provided condition against a DataFrame by using byparsing library of python 
     it handle  the parenthesis and logical operators on its own 

    Parameters:
        df (pd.DataFrame): The DataFrame to evaluate the condition against.
        user_input (str): The user-provided condition string with references to condition_dict.
        condition_dict (dict): A dictionary mapping references to conditions.

    Returns:
        pd.DataFrame or None: The filtered DataFrame if the condition is valid, or None if there's a parsing error.
    """
    metadata = []
    def replace_references(match):
        reference = match.group(0)
        if reference in condition_dict:
            return f"({condition_dict[reference]})"
        return reference

    # Replace references with conditions from the dictionary
    user_input = pp.re.sub(r'\b[cC]\d+\b', replace_references, user_input)
    print(user_input)
    df = df.query(user_input)
    metadata.append(f"""df = df.query("{user_input}")""")
    try:
        return df , metadata 
    except pd.errors.ParserError:
        return None 

    

@st.cache_data
def apply_encoding(df, encoding_col, encoding_type, class_list):
    """
    Apply data encoding to a DataFrame column.

    Parameters:
        df (pd.DataFrame): The DataFrame to apply encoding to.
        encoding_col (str): The column to be encoded.
        encoding_type (str): The type of encoding to apply ('Label encoding', 'Ordinal encoding', 'One-hot Encoding').
        class_list (list): A list of classes for ordinal encoding (ignored for other encoding types).

    Returns:
        pd.DataFrame, dict: The DataFrame with encoding applied and a label mapping dictionary.
    """ 
    if encoding_type == "Label encoding":
        le = sklearn.preprocessing.LabelEncoder()
        encoded_col = f"{encoding_col}_encoded"
        df[encoded_col] = le.fit_transform(df[encoding_col].values)
        label_map = dict(zip(df[encoding_col], df[encoded_col]))
       

    if encoding_type == "Ordinal encoding":
        encoded_dict = {}
        for i in class_list:
            encoded_dict[i] = len(class_list) - class_list.index(i)
        label_map = encoded_dict
        df[f"{encoding_col}_encoded"] = df[encoding_col].map(encoded_dict)
        

    if encoding_type == "One-hot Encoding":
        one_hot_encoded_df = pd.get_dummies(df, columns=[encoding_col], drop_first=True, dtype='int64')
        df = one_hot_encoded_df
        label_map = {}

    return df, label_map

@st.cache_data
def apply_scaling(df, scaling_type, scale_column, operation_type):
    """
    Apply data scaling to a DataFrame.

    Parameters:
        df (pd.DataFrame): The DataFrame to apply scaling to.
        scaling_type (str): The type of scaling to apply ('Standard Scaling(Z-Score)', 'MinMax Scaling', 'Robust Scaling').

    Returns:
        pd.DataFrame: The DataFrame with scaling applied to numeric columns.
    """
    scaler = None  # Initialize the scaler variable outside the conditionals
    
    if scaling_type == 'Standard Scaling':
        scaler = sklearn.preprocessing.StandardScaler()
    elif scaling_type == 'MinMax Scaling':
        scaler = sklearn.preprocessing.MinMaxScaler()
    elif scaling_type == 'Robust Scaling':
        scaler = sklearn.preprocessing.RobustScaler()

    if operation_type == "Single Column" and scale_column in df.columns:
        scaled_column = scaler.fit_transform(df[[scale_column]])  # Fit and transform the single column
        df[f"{scale_column}_scaled"] = scaled_column  # Add the scaled column

    elif operation_type == "Entire DataFrame":
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = scaler.fit_transform(df[numeric_columns])  # Fit and transform all numeric columns

    return df

@st.cache_data
def apply_rolling(df, shift_roll_col, window_size, min_periods, rolling_functions, is_center):
    temp_df = df.copy()
    rolling_result = temp_df[shift_roll_col].rolling(window=window_size, min_periods=min_periods, center=is_center).agg(rolling_functions)
    rolling_result = rolling_result.to_frame()
    rolling_result.columns = [f'{col}_{rolling_functions}_rolling' for col in rolling_result.columns]
    df = pd.concat([df, rolling_result], axis=1)
    return df

# min-periods requires a set number of items to appear in order  to calculate the moving average 

@st.cache_data
def apply_shifting(df, shift_roll_col, shift_period):
    """
    Apply rolling computations to a DataFrame column.

    Parameters:
        df (pd.DataFrame): The DataFrame to apply rolling computations to.
        shift_roll_col (str): The column for rolling computations.
        window_size (int): The size of the rolling window.
        min_periods (int): The minimum number of periods required for each computation.
        rolling_functions (str or list): The rolling functions to apply (e.g., 'mean', ['mean', 'std']).
        is_center (bool): Whether to center the rolling window.

    Returns:
        pd.DataFrame: The DataFrame with rolling computations added as new columns.
    """
    df[f"{shift_roll_col}_shifted_{shift_period}"] = df[shift_roll_col].shift(shift_period)
    return df

@st.cache_data
def apply_arithmetic_operation(df, arithmetic_col, arithmetic_condition  , selected_functions=[], power_to=0 , log_function = None):
    """
    Apply arithmetic operations to a DataFrame based on user-defined conditions.

    Parameters:
    - df (pd.DataFrame): The DataFrame to apply arithmetic operations to.
    - arithmetic_col (str): The name of the column to apply the operations on.
    - arithmetic_condition (str): The type of arithmetic operation ('trigonometric', 'power/root', 'log').
    - selected_functions (list): List of trigonometric functions to apply (for 'trigonometric' condition).
    - power_to (int): The power to raise the column values to (for 'power/root' condition).
    - log_function (str): The type of logarithmic function to apply ('loge' or 'log10' for 'log' condition).

    Returns:
    - pd.DataFrame: The DataFrame with arithmetic operations applied.
    """
 
    if arithmetic_condition == 'trigonometric':
        if len(selected_functions)>0:
            for val in selected_functions:
                df[f'{arithmetic_col}_{val}'] = get_trigonometric_value(df[arithmetic_col], val)

    elif arithmetic_condition == 'power/root':
        df[f"{arithmetic_col}^{power_to}"] = df[arithmetic_col].pow(power_to)

    elif arithmetic_condition == "logarithm":
            if log_function == "loge":
                df[f'{arithmetic_col}_loge'] = df[arithmetic_col].apply(lambda x: math.log(x) if x > 0 else np.nan)
            elif log_function == "log10":
                df[f'{arithmetic_col}_log10'] = df[arithmetic_col].apply(lambda x: np.log10(x) if x > 0 else np.nan)
            else:
              raise ValueError("Invalid log_function. Use 'loge' or 'log10'.")
    else:
        st.info("Select the operation to be performed")

    return df


@st.cache_data
def apply_logarithm_function(df, df_col, log_function):
    """These function calculate the logs value of the particular column df_col by using math inbuilt module of python and contact with the final df
    loge = natural logarithm 
    log10 = base 10 logarithm 

    Args:
        df (_type_): _description_
        df_col (_type_): _description_
        log_function (_type_): _description_

    Raises:
        ValueError: _description_

    Returns:
        _type_: DataFrame df 
    """
    if log_function == "loge":
        df[f'{df_col}_loge'] = df[df_col].apply(lambda x: math.log(x) if x > 0 else np.nan)
    elif log_function == "log10":
        df[f'{df_col}_log10'] = df[df_col].apply(lambda x: np.log10(x) if x > 0 else np.nan)
    else:
        raise ValueError("Invalid log_function. Use 'loge' or 'log10'.")
    
    return df 

@st.cache_data
def apply_arithematic_multicol_operation(df, formula_str, col_name):
    df[col_name] = eval(formula_str)
    return df

@st.cache_data
def apply_diff_function(df ,diff_col , period):
    """
    Calculate the difference between values in a DataFrame column.

    Parameters:
        df (pd.DataFrame): The DataFrame to calculate differences in.
        diff_col (str): The column to calculate differences for.
        period (int): The number of rows apart to calculate differences.

    Returns:
        pd.DataFrame: The DataFrame with difference values added as a new column.
    """
    # metadata = []
    df[f"{diff_col}_diff"]  = df[diff_col].diff(periods =period)

    return df 


# EDA
# Define the plotting function
def plot_categorical_data(data, column, plot_type, display_area):
    """
    Plots a categorical column based on the selected plot type.

    Parameters:
    - data: The DataFrame containing the data.
    - column: The column to plot.
    - plot_type: The type of plot ("Count_plot" or "Pie chart").
    - display_area: Streamlit column or placeholder to display the plot.
    """
    plt.figure(figsize=(6, 5))
    
    if plot_type == "Count_plot":
        # Create a count plot
        sns.countplot(x=data[column])
        plt.title(f'Count Plot of {column}')
        plt.xlabel(column)
        plt.ylabel('Count')
    elif plot_type == "Pie chart":
        # Create a pie chart
        data[column].value_counts().plot.pie(autopct='%1.1f%%', colors=sns.color_palette('pastel'))
        plt.title(f'Pie Chart of {column}')
        plt.ylabel('')
    
    # Display the plot in the specified display area
    display_area.pyplot(plt)
    plt.close()  # Close the plot to avoid overlapping issues in Streamlit


# Define the plotting function for numerical data
def plot_numerical_data(data, column, plot_type, display_area):
    """
    Plots a numerical column based on the selected plot type.

    Parameters:
    - data: The DataFrame containing the data.
    - column: The column to plot.
    - plot_type: The type of plot ("Histogram", "Distplot", or "Boxplot").
    - display_area: Streamlit column or placeholder to display the plot.
    """
    plt.figure(figsize=(8, 5))
    
    if plot_type == "Histogram":
        # Create a histogram
        sns.histplot(data[column], bins=10, kde=True)
        plt.title(f'Histogram of {column}')
        plt.xlabel(column)
        plt.ylabel('Frequency')
        
    elif plot_type == "Distplot":
        # Create a distribution plot
        sns.distplot(data[column], bins=10, kde=True)
        plt.title(f'PDF Plot of {column}')
        plt.xlabel(column)
        plt.ylabel('Density')
        
    elif plot_type == "Boxplot":
        # Create a box plot
        sns.boxplot(y=data[column] , orient ='h')
        plt.title(f'Box Plot of {column}')
        plt.ylabel(column)
    
    # Display the plot in the specified display area
    display_area.pyplot(plt)
    plt.close()  # Close the plot to avoid overlapping issues in Streamlit




"""
Data Exploration
"""

@st.cache_data
def corr_plot(data):
    fig, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(data, cmap='viridis', ax=ax)
    return fig

@st.cache_data
def pairplot_fig(data, col):
    fig= sns.pairplot(data[col])
    return fig

@st.cache_data
def create_plotly_chart(chart_type, data, x_col, y_col):
    if chart_type == 'bar':
        fig = ex.bar(data, x=x_col, y=y_col)
    elif chart_type == 'line':
        fig = ex.line(data, x=x_col, y=y_col)
    elif chart_type == 'histogram':
        fig = ex.histogram(data, x=x_col, y=y_col)
    elif chart_type == 'area':
        fig = ex.area(data, x=x_col, y=y_col)

    return fig

@st.cache_data
def scatter_plot(data, x_col, y_col, color_col, size):
    fig = ex.scatter(data, x=x_col, y=y_col, color=color_col)
    fig.update_traces(marker_size=size)
    return fig

@st.cache_data
def pie_chart(data, value, name):
    fig = ex.pie(data,values= value, names=name)
    return fig

@st.cache_data
def time_series_plot(data, y_col, color):
    fig = ex.line(data, x=data.index, y=y_col)
    fig.update_xaxes(rangeslider_visible=True,rangeselector=dict(buttons=list([dict(count=1, label="1y", step="year", stepmode="backward"),dict(count=2, label="3y", step="year", stepmode="backward"),dict(count=3, label="5y", step="year", stepmode="backward"),dict(step="all")])))
    fig.update_traces(line_color = color)
    return fig

@st.cache_data
def decomposition_plot(data, y_col, model):
    result = seasonal_decompose(data[y_col], model=model, period=12)
    res_fig = result.plot()
    return res_fig

@st.cache_data
def acf_plot(data, y_col, lags):
    fig, ax = plt.subplots(figsize=(12,4))
    plot_acf(data[y_col], lags=lags, ax=ax)
    plt.xlabel('Lag')
    return fig


@st.cache_data
def pacf_plot(data, y_col, lags):
    fig, ax = plt.subplots(figsize=(12,4))
    plot_pacf(data[y_col], lags=lags, ax=ax)
    plt.xlabel('Lag')
    return fig


@st.cache_data
def pca_plot(data, size, color):
    fig_pca = ex.scatter(data, x='PC1', y='PC2')
    fig_pca.update_traces(marker_size=size, marker_color= color)
    return fig_pca 

@st.cache_data
def tsne_plot(data, size, color):
    fig_tsne = ex.scatter(data, x='X', y='Y')
    fig_tsne.update_traces(marker_size=size, marker_color = color)
    return fig_tsne

@st.cache_data
def line_3d_plot(data, x_col, y_col, z_col):
    fig = ex.line_3d(data, x=x_col, y=y_col, z=z_col)
    return fig

@st.cache_data
def scatter_3d_plot(data, x_col, y_col, z_col, c_col, size):
  fig = ex.scatter_3d(data, x=x_col, y=y_col,z=z_col, color=c_col)                    
  fig.update_traces(marker_size=size)
  return fig


@st.cache_data
def surface_3d_plot(data, x_col, y_col, z_col):
    fig = go.Figure(data=[go.Surface(z=data[z_col], x=data[x_col], y=data[y_col])])
    return fig

"""
Modelling
"""
@st.cache_data
def create_models_dataframe(algo:str):

    if algo == 'Regression':
        df = pd.DataFrame({
            'Models': ['Linear Regression', 'Random Forest','Decision Tree', 'Support Vector Machine','XGBoost','Gradient Boosting','K-Nearest Neighbors' ,'SGDRegressor'],
        })

    elif algo == 'Classification':
        df = pd.DataFrame({
            'Models': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'K-Nearest Neighbors', 'Naive Bayes', 'Support Vector Machine' ,'Gradient Boosting' ,'AdaBoost' , 'Multi-layer Perceptron classifier' ],
        })
    else:
        df = pd.DataFrame({
            'Models': ['SARIMAX' , 'Prophet' , 'LSTM'],
        })

    df['Check'] = False

    return df


@st.cache_data
def check_if_column_type(df: pd.DataFrame, column_name: str) -> str:
    
    # Get the dtype of the column
    col_type = df[column_name].dtype
    
    # Check if it's numeric
    if np.issubdtype(col_type, np.number):
        return 'Regression'
    
    # Check if it's datetime
    elif np.issubdtype(col_type, np.datetime64):
        return 'Time-Series'
    
    # Check if it's categorical
    elif col_type == 'object':
        return 'Classification'
    
    # If it's none of the above, return 'other'
    else:
        return 'other'
    


# def get_mlflow_experiments_name():
#     experiments = []
#     for experiment in mlflow.search_experiments():
#         name = experiment.name
#         if name == "Default":
#             continue
#         else:
#             experiments.append(name)
#     return experiments



def delete_api(experiment_name):
    try:
        for x in bentoml.models.list():
            if bentoml.models.get(str(x.tag).split(":")[0]).info.labels["experiment_name"] == experiment_name:
                bentoml.models.delete(str(x.tag).split(":")[0])

    except Exception as e:
        print(f"Exception Occured while deleting the data: {experiment_name}")



def plot_confusion_matrix(confusion_matrix, class_labels, figsize=(8, 6)):
    """
    Plot a heatmap of a confusion matrix using Seaborn.

    Parameters:
    - confusion_matrix (array-like): The confusion matrix as a 2D array.
    - class_labels (list): List of class labels.
    - figsize (tuple): Figure size (width, height).

    Returns:
    - Matplotlib figure.
    """
    
    # Create a Seaborn heatmap
    plt.figure(figsize=figsize)
    sns.set(font_scale=1.2)  # Adjust font size
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()


@st.cache_data
def get_experiment_id(run_id):
    """
    Retrieve the experiment ID associated with a specific MLflow run.

    Parameters:
    - run_id (str): Unique identifier for the MLflow run.

    Returns:
    - str: Experiment ID corresponding to the provided run ID.
    """
    client = mlflow.tracking.MlflowClient()
    run_info = client.get_run(run_id)
    return run_info.info.experiment_id


@st.cache_data
def generate_schedule_dates(start_date, start_time, n_periods, frequency):
    """
    Generate a list of schedule dates based on the specified parameters.

    Parameters:
    - start_date (str): The starting date in the format 'YYYY-MM-DD'.
    - start_time (str): The starting time in the format 'HH:MM:SS'.
    - n_periods (int): Number of periods (dates) to generate.
    - frequency (str): Frequency of the schedule ('daily', 'weekly', etc.).

    Returns:
    - list: List of schedule dates as Pendulum datetime objects.
    """
    start_datetime = pendulum.parse(f"{start_date} {start_time}")
    interval = c.FREQUENCY_MAPPING.get(frequency.lower(), timedelta(days=1))
    schedule_dates = [start_datetime + i * interval for i in range(n_periods)]
    return schedule_dates



@st.cache_data        
def fetch_data_and_process(data_config_value , rolling):
    start_time = pendulum.parse(data_config_value["start_time"])
    if rolling:
        start_time -= timedelta(days=int(data_config_value["period"]))
    df = iosense_data.data_query(
        device_id=data_config_value["device_id"],
        sensors=data_config_value["sensors_list"],
        start_time=start_time,
        end_time=datetime.now(),
        cal=data_config_value["cal"],
        IST=data_config_value["ist"],
        db=data_config_value["gcs"]
    )
    for task_code in data_config_value["task"]:
        exec(task_code)
    return df


@st.cache_data  
def data_modelling(config):
    algorithm = config.get("algorithm", "")
    if algorithm == 'Regression':
        route = 'regression'
    elif algorithm == 'Time-Series':
        models = config.get("models", [])
        if "LSTM" in models:
            selectedType = config.get("selectedType", "")
            route = 'custom_lstm' if selectedType == "Custom" else 'basic_lstm'
        else:
            route = 'timeseries'
    elif algorithm == 'Classification':
        route = 'classification'
    if route:
        response = requests.post(f"{base_url}{route}", json=config)
        return response.status_code, response.json() if response.ok else response.text
    else:
        return 404, None




@st.cache_data
def delete_tasks(task_ids):
    print("Hello WOrld")
    try:
        for task_id in task_ids:
            async_result = AsyncResult(task_id)
            if  async_result:
                async_result.revoke(terminate=True)
                st.toast(f"Task {task_id} revoked successfully.")
            else:
                print(f"Task {task_id} has already been executed, cannot revoke.")
    except Exception as e:
        print(f"Error deleting tasks: {e}")


@st.cache_data
def scrape_data_from_web(url: str) -> dict:
    """
    Scrape data from a given URL using BeautifulSoup.

    Args:
        url (str): The URL to scrape data from.

    Returns:
        dict: Scraped data in a structured format.
    """
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Example: Extracting all text from paragraphs
        data = {'paragraphs': [p.get_text() for p in soup.find_all('p')]}
        
        st.success("Successfully scraped data from the web")
        return data
    except Exception as e:
        st.error(f"Failed to scrape data from the web: {e}")
        return {}

@st.cache_data
def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean', columns: list = None) -> pd.DataFrame:
    """
    Handle missing values in the DataFrame using various strategies.
    
    Args:
        df: Input DataFrame
        strategy: Strategy to handle missing values ('mean', 'median', 'mode', 'ffill', 'bfill')
        columns: List of columns to process (None means all columns)
    """
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
        
    for col in columns:
        if strategy == 'mean':
            df[col].fillna(df[col].mean(), inplace=True)
        elif strategy == 'median':
            df[col].fillna(df[col].median(), inplace=True)
        elif strategy == 'mode':
            df[col].fillna(df[col].mode()[0], inplace=True)
        elif strategy in ['ffill', 'bfill']:
            df[col].fillna(method=strategy, inplace=True)
            
    return df

@st.cache_data
def feature_selection(df: pd.DataFrame, target: str, method: str = 'correlation', n_features: int = None) -> tuple[pd.DataFrame, list]:
    """
    Perform feature selection using various methods.
    
    Args:
        df: Input DataFrame
        target: Target variable name
        method: Feature selection method ('correlation', 'mutual_info', 'variance')
        n_features: Number of features to select
    """
    from sklearn.feature_selection import SelectKBest, mutual_info_regression, VarianceThreshold
    
    X = df.drop(columns=[target])
    y = df[target]
    
    if method == 'correlation':
        # Select features based on correlation with target
        correlations = abs(X.corrwith(y))
        selected_features = correlations.nlargest(n_features).index.tolist()
    
    elif method == 'mutual_info':
        # Select features based on mutual information
        selector = SelectKBest(score_func=mutual_info_regression, k=n_features)
        selector.fit(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
    
    elif method == 'variance':
        # Select features based on variance threshold
        selector = VarianceThreshold(threshold=0.01)
        selector.fit(X)
        selected_features = X.columns[selector.get_support()].tolist()
        
    return df[selected_features + [target]], selected_features


@st.cache_data
def dimensionality_reduction(df: pd.DataFrame, method: str = 'pca', n_components: int = 2) -> pd.DataFrame:
    """
    Perform dimensionality reduction using various methods.
    
    Args:
        df: Input DataFrame
        method: Reduction method ('pca', 'tsne')
        n_components: Number of components to reduce to
    """
    
    if method == 'pca':
        reducer = PCA(n_components=n_components)
    elif method == 'tsne':
        reducer = TSNE(n_components=n_components)
        
    reduced_data = reducer.fit_transform(df)
    return pd.DataFrame(reduced_data, columns=[f'Component_{i+1}' for i in range(n_components)])



@st.cache_data
def handle_categorical_encoding(df: pd.DataFrame, columns: list = None, method: str = 'label') -> pd.DataFrame:
    """
    Handle categorical variable encoding using various methods.
    
    Args:
        df: Input DataFrame
        columns: List of categorical columns to encode
        method: Encoding method ('label', 'onehot', 'target', 'frequency')
    """
    df = df.copy()
    if columns is None:
        columns = df.select_dtypes(include=['object', 'category']).columns
        
    if method == 'label':
        for col in columns:
            df[f'{col}_encoded'] = pd.factorize(df[col])[0]
    elif method == 'onehot':
        df = pd.get_dummies(df, columns=columns, prefix_sep='_')
    elif method == 'frequency':
        for col in columns:
            frequency_map = df[col].value_counts(normalize=True)
            df[f'{col}_freq_encoded'] = df[col].map(frequency_map)
            
    return df

