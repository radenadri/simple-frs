#!/usr/bin/env python3
"""
Example usage script for the DeepFace Recognition API

This script demonstrates how to use the face recognition API
with actual image files.
"""

import requests
import base64
import json
import os
from pathlib import Path

API_BASE_URL = "http://localhost:8000/api/v1"


class FaceRecognitionClient:
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url

    def encode_image_to_base64(self, image_path: str) -> str:
        """Convert image file to base64 string"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def check_health(self) -> bool:
        """Check if the API service is running"""
        try:
            response = requests.get(f"{self.base_url.replace('/api/v1', '')}/health")
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def register_face(self, person_id: str, image_path: str, name: str = None) -> dict:
        """Register a new face"""
        try:
            image_base64 = self.encode_image_to_base64(image_path)

            payload = {"person_id": person_id, "image": image_base64}

            if name:
                payload["name"] = name

            response = requests.post(f"{self.base_url}/faces/register", json=payload)

            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            else:
                return {"success": False, "error": response.json()}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def recognize_face(self, image_path: str, threshold: float = 0.6) -> dict:
        """Recognize a face from the registered faces"""
        try:
            image_base64 = self.encode_image_to_base64(image_path)

            payload = {"image": image_base64, "threshold": threshold}

            response = requests.post(f"{self.base_url}/faces/recognize", json=payload)

            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            elif response.status_code == 404:
                return {"success": False, "error": "No matching face found"}
            else:
                return {"success": False, "error": response.json()}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def verify_faces(self, image1_path: str, image2_path: str) -> dict:
        """Verify if two faces belong to the same person"""
        try:
            image1_base64 = self.encode_image_to_base64(image1_path)
            image2_base64 = self.encode_image_to_base64(image2_path)

            payload = {"image1": image1_base64, "image2": image2_base64}

            response = requests.post(f"{self.base_url}/faces/verify", json=payload)

            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            else:
                return {"success": False, "error": response.json()}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_faces(self) -> dict:
        """Get list of all registered faces"""
        try:
            response = requests.get(f"{self.base_url}/faces")

            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            else:
                return {"success": False, "error": response.json()}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def delete_face(self, person_id: str) -> dict:
        """Delete a registered face"""
        try:
            response = requests.delete(f"{self.base_url}/faces/{person_id}")

            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            elif response.status_code == 404:
                return {"success": False, "error": "Face not found"}
            else:
                return {"success": False, "error": response.json()}

        except Exception as e:
            return {"success": False, "error": str(e)}


def main():
    """Example usage of the Face Recognition API"""

    # Initialize client
    client = FaceRecognitionClient()

    # Check if service is running
    print("Checking API health...")
    if not client.check_health():
        print("❌ API service is not running. Please start the service first.")
        print("Run: docker-compose up --build")
        return

    print("✅ API service is running")
    print("-" * 50)

    # Example image paths (you need to provide actual images)
    # Create a 'test_images' directory and add some face images
    test_images_dir = Path("test_images")

    if not test_images_dir.exists():
        print(
            f"📁 Please create a '{test_images_dir}' directory and add some face images"
        )
        print("Example structure:")
        print("test_images/")
        print("├── person1.jpg")
        print("├── person2.jpg")
        print("├── test_image.jpg")
        print("└── ...")
        return

    # Get list of images
    image_files = (
        list(test_images_dir.glob("*.jpg"))
        + list(test_images_dir.glob("*.png"))
        + list(test_images_dir.glob("*.jpeg"))
    )

    if len(image_files) < 2:
        print("❌ Please add at least 2 image files to the test_images directory")
        return

    print(f"📸 Found {len(image_files)} image files")

    # Example 1: Register faces
    print("\n1. Registering faces...")
    for i, image_file in enumerate(image_files[:3]):  # Register first 3 images
        person_id = f"person_{i + 1}"
        name = f"Test Person {i + 1}"

        result = client.register_face(person_id, str(image_file), name)
        if result["success"]:
            print(f"✅ Registered {person_id} ({image_file.name})")
        else:
            print(f"❌ Failed to register {person_id}: {result['error']}")

    # Example 2: List registered faces
    print("\n2. Listing registered faces...")
    result = client.list_faces()
    if result["success"]:
        faces = result["data"]
        print(f"📋 Found {len(faces)} registered faces:")
        for face in faces:
            print(f"   - {face['person_id']}: {face.get('name', 'No name')}")
    else:
        print(f"❌ Failed to list faces: {result['error']}")

    # Example 3: Recognize a face
    if len(image_files) > 3:
        print("\n3. Testing face recognition...")
        test_image = image_files[3]  # Use 4th image for testing

        result = client.recognize_face(str(test_image), threshold=0.6)
        if result["success"]:
            data = result["data"]
            print(f"✅ Recognized face in {test_image.name}:")
            print(f"   Person: {data['person_id']}")
            print(f"   Name: {data.get('name', 'No name')}")
            print(f"   Confidence: {data['confidence']:.2f}")
            print(f"   Distance: {data['distance']:.3f}")
        else:
            print(f"❌ Face recognition failed: {result['error']}")

    # Example 4: Face verification
    if len(image_files) >= 2:
        print("\n4. Testing face verification...")
        image1 = image_files[0]
        image2 = image_files[1]

        result = client.verify_faces(str(image1), str(image2))
        if result["success"]:
            data = result["data"]
            print(f"🔍 Verification result for {image1.name} vs {image2.name}:")
            print(f"   Verified: {'✅ YES' if data['verified'] else '❌ NO'}")
            print(f"   Confidence: {data['confidence']:.2f}")
            print(f"   Distance: {data['distance']:.3f}")
            print(f"   Threshold: {data['threshold']}")
        else:
            print(f"❌ Face verification failed: {result['error']}")

    # Example 5: Delete a face (optional)
    print("\n5. Face management...")
    print("Would you like to delete a registered face? (y/n): ", end="")

    # For demo purposes, we'll skip the deletion
    print("Skipping deletion for demo...")

    print("\n" + "=" * 50)
    print("✅ API testing completed!")
    print("\n💡 Tips:")
    print("- Use clear, well-lit face images for better results")
    print("- Adjust the threshold (0.0-1.0) based on your accuracy needs")
    print("- Lower threshold = more strict matching")
    print("- Higher threshold = more lenient matching")


if __name__ == "__main__":
    main()
