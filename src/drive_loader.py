import os
import io
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# If modifying these scopes, delete the file token.json.
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
TOKEN_FILE = 'token.json'
CREDENTIALS_FILE = 'credentials.json'

def get_drive_service():
    """Authenticates and returns a Google Drive API service."""
    creds = None
    # The file token.json stores the user's access and refresh tokens, and is
    # created automatically when the authorization flow completes for the first
    # time.
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    
    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                raise FileNotFoundError(f"Missing '{CREDENTIALS_FILE}'. Please download it from Google Cloud Console.")
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open(TOKEN_FILE, 'w') as token:
            token.write(creds.to_json())

    service = build('drive', 'v3', credentials=creds)
    return service

def list_files_in_folder(service, folder_id):
    """Lists basic info for files in a specific Google Drive folder."""
    query = f"'{folder_id}' in parents and trashed = false"
    files = []
    page_token = None
    
    try:
        while True:
            results = service.files().list(
                q=query, 
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=page_token
            ).execute()
            
            files.extend(results.get('files', []))
            page_token = results.get('nextPageToken', None)
            if page_token is None:
                break
        return files
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

def download_file(service, file_id, file_name, destination_folder="downloads"):
    """Downloads a file from Google Drive."""
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
        
    try:
        request = service.files().get_media(fileId=file_id)
        file_path = os.path.join(destination_folder, file_name)
        
        with io.FileIO(file_path, 'wb') as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while done is False:
                status, done = downloader.next_chunk()
        return file_path
    except Exception as e:
        import traceback
        print(f"Failed to download {file_name}: {e}")
        traceback.print_exc()
        return None

def download_folder_contents(folder_id, destination_folder="downloads", existing_files=None):
    """Convenience function to download all valid supported files from a folder.
    Returns a list of dicts: {'path': local_path, 'drive_url': google_drive_url, 'name': file_name}
    """
    if existing_files is None:
        existing_files = set()
        
    service = get_drive_service()
    files = list_files_in_folder(service, folder_id)
    
    downloaded_files = []
    
    # Supported MIME types
    supported_mimes = [
        'application/pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document', # docx
        'application/msword', # doc
        'image/jpeg',
        'image/png',
        'image/webp'
    ]
    
    print(f"Found {len(files)} total files in Google Drive folder.")
    
    for file in files:
        if file['mimeType'] not in supported_mimes:
            print(f"Skipping unsupported file: {file['name']} (Type: {file['mimeType']})")
            continue
            
        if file['name'] in existing_files:
            print(f"Skipping already indexed file: {file['name']}")
            continue
            
        print(f"Downloading {file['name']}...")
        path = download_file(service, file['id'], file['name'], destination_folder)
        if path:
            drive_url = f"https://drive.google.com/file/d/{file['id']}/view"
            downloaded_files.append({
                "path": path,
                "drive_url": drive_url,
                "name": file['name']
            })
            
    return downloaded_files
