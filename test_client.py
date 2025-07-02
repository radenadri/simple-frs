import requests
import base64
import json
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000/api/v1"


def encode_image_to_base64(image_path: str) -> str:
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_health_check():
    """Test health check endpoint"""
    response = requests.get(f"{BASE_URL.replace('/api/v1', '')}/health")
    print(f"Health Check: {response.status_code} - {response.json()}")


def test_register_face(person_id: str, image_path: str, name: str = None):
    """Test face registration"""
    try:
        image_base64 = encode_image_to_base64(image_path)

        payload = {"person_id": person_id, "image": image_base64, "name": name}

        response = requests.post(f"{BASE_URL}/faces/register", json=payload)
        print(f"Register Face ({person_id}): {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200

    except Exception as e:
        print(f"Error registering face: {e}")
        return False


def test_recognize_face(image_path: str, threshold: float = 0.6):
    """Test face recognition"""
    try:
        image_base64 = encode_image_to_base64(image_path)

        payload = {"image": image_base64, "threshold": threshold}

        response = requests.post(f"{BASE_URL}/faces/recognize", json=payload)
        print(f"Recognize Face: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200

    except Exception as e:
        print(f"Error recognizing face: {e}")
        return False


def test_verify_faces(image1_path: str, image2_path: str):
    """Test face verification"""
    try:
        image1_base64 = encode_image_to_base64(image1_path)
        image2_base64 = encode_image_to_base64(image2_path)

        payload = {"image1": image1_base64, "image2": image2_base64}

        response = requests.post(f"{BASE_URL}/faces/verify", json=payload)
        print(f"Verify Faces: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200

    except Exception as e:
        print(f"Error verifying faces: {e}")
        return False


def test_list_faces():
    """Test listing registered faces"""
    try:
        response = requests.get(f"{BASE_URL}/faces")
        print(f"List Faces: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200

    except Exception as e:
        print(f"Error listing faces: {e}")
        return False


def test_delete_face(person_id: str):
    """Test face deletion"""
    try:
        response = requests.delete(f"{BASE_URL}/faces/{person_id}")
        print(f"Delete Face ({person_id}): {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200

    except Exception as e:
        print(f"Error deleting face: {e}")
        return False


if __name__ == "__main__":
    print("Testing hirevo-frs")
    print("=" * 50)

    # Test health check
    test_health_check()
    print()

    # Note: You need to provide actual image paths for testing
    # Example usage (uncomment and modify paths):

    # # Test registering faces
    # print("Testing face registration...")
    # test_register_face("john_doe", "path/to/john_image.jpg", "John Doe")
    # test_register_face("jane_smith", "path/to/jane_image.jpg", "Jane Smith")
    # print()

    # # Test listing registered faces
    # print("Testing list faces...")
    # test_list_faces()
    # print()

    # # Test face recognition
    # print("Testing face recognition...")
    # test_recognize_face("path/to/test_image.jpg")
    # print()

    # # Test face verification
    # print("Testing face verification...")
    # test_verify_faces("path/to/image1.jpg", "path/to/image2.jpg")
    # print()

    # # Test deleting a face
    # print("Testing face deletion...")
    # test_delete_face("john_doe")

    print(
        "Please uncomment and modify the test cases above with actual image paths to run tests."
    )
