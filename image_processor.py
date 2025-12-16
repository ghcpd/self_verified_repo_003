import cv2
import os
import sys


class ImageProcessor:
    """
    A simple image processor using OpenCV (cv2) library.
    Supports resize, compress, and grayscale conversion operations.
    """
    
    def __init__(self, input_path):
        """
        Initialize the ImageProcessor with an input image path.
        
        Args:
            input_path (str): Path to the input image file
        """
        self.input_path = input_path
        self.image = None
        self.load_image()
    
    def load_image(self):
        """Load the image from the input path."""
        if not os.path.exists(self.input_path):
            raise FileNotFoundError(f"Image file not found: {self.input_path}")
        
        self.image = cv2.imread(self.input_path)
        if self.image is None:
            raise ValueError(f"Failed to load image: {self.input_path}")
        
        print(f"Image loaded successfully: {self.input_path}")
        print(f"Original size: {self.image.shape[1]}x{self.image.shape[0]}")
    
    def resize(self, width=None, height=None, scale=None, output_path="resized.jpg"):
        """
        Resize the image to specified dimensions or scale.
        
        Args:
            width (int): Target width in pixels
            height (int): Target height in pixels
            scale (float): Scale factor (e.g., 0.5 for half size)
            output_path (str): Path to save the resized image
        
        Returns:
            numpy.ndarray: Resized image
        """
        if scale is not None:
            # Resize by scale factor
            new_width = int(self.image.shape[1] * scale)
            new_height = int(self.image.shape[0] * scale)
        elif width is not None and height is not None:
            # Resize to specific dimensions
            new_width = width
            new_height = height
        elif width is not None:
            # Resize maintaining aspect ratio based on width
            aspect_ratio = self.image.shape[0] / self.image.shape[1]
            new_width = width
            new_height = int(width * aspect_ratio)
        elif height is not None:
            # Resize maintaining aspect ratio based on height
            aspect_ratio = self.image.shape[1] / self.image.shape[0]
            new_height = height
            new_width = int(height * aspect_ratio)
        else:
            raise ValueError("Please specify width, height, or scale")
        
        resized = cv2.resize(self.image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(output_path, resized)
        print(f"Resized image saved to: {output_path} (Size: {new_width}x{new_height})")
        return resized
    
    def compress(self, quality=85, output_path="compressed.jpg"):
        """
        Compress the image with specified quality.
        
        Args:
            quality (int): JPEG quality (0-100, higher is better quality)
            output_path (str): Path to save the compressed image
        
        Returns:
            bool: True if successful
        """
        if quality < 0 or quality > 100:
            raise ValueError("Quality must be between 0 and 100")
        
        # JPEG compression parameters
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        cv2.imwrite(output_path, self.image, encode_param)
        
        # Get file sizes for comparison
        original_size = os.path.getsize(self.input_path)
        compressed_size = os.path.getsize(output_path)
        compression_ratio = (1 - compressed_size / original_size) * 100
        
        print(f"Compressed image saved to: {output_path}")
        print(f"Original size: {original_size / 1024:.2f} KB")
        print(f"Compressed size: {compressed_size / 1024:.2f} KB")
        print(f"Compression ratio: {compression_ratio:.2f}%")
        return True
    
    def to_grayscale(self, output_path="grayscale.jpg"):
        """
        Convert the image to grayscale (black and white).
        
        Args:
            output_path (str): Path to save the grayscale image
        
        Returns:
            numpy.ndarray: Grayscale image
        """
        grayscale = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(output_path, grayscale)
        print(f"Grayscale image saved to: {output_path}")
        return grayscale
    
    def apply_all(self, output_dir="output"):
        """
        Apply all processing methods and save results to output directory.
        
        Args:
            output_dir (str): Directory to save all processed images
        """
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        print("\n=== Applying all processing methods ===\n")
        
        # Resize to 50% scale
        self.resize(scale=0.5, output_path=os.path.join(output_dir, "resized_50percent.jpg"))
        
        # Resize to specific dimensions
        self.resize(width=800, height=600, output_path=os.path.join(output_dir, "resized_800x600.jpg"))
        
        # Compress with different quality levels
        self.compress(quality=90, output_path=os.path.join(output_dir, "compressed_high_quality.jpg"))
        self.compress(quality=50, output_path=os.path.join(output_dir, "compressed_low_quality.jpg"))
        
        # Convert to grayscale
        self.to_grayscale(output_path=os.path.join(output_dir, "grayscale.jpg"))
        
        print(f"\nAll processed images saved to: {output_dir}")


def main():
    """Main function to demonstrate usage."""
    if len(sys.argv) < 2:
        print("Usage: python image_processor.py <image_path>")
        print("\nExample:")
        print("  python image_processor.py input.jpg")
        print("\nThis will process the image and save results to 'output' directory")
        sys.exit(1)
    
    input_image = sys.argv[1]
    
    try:
        # Create processor instance
        processor = ImageProcessor(input_image)
        
        # Apply all processing methods
        processor.apply_all()
        
        print("\n=== Processing completed successfully! ===")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
