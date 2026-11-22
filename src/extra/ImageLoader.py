import cv2


class ImageLoader:
    path = None
    image = None
    
    def __init__(self, path):
        self.path = path

    def loadImage(self):
        self.image = cv2.imread(self.path)
        if self.image is None:
            raise FileNotFoundError(f"Image not found at path: {self.path}")
        
    def getCopy(self):
        if self.image is None:
            raise ValueError("Image not loaded")
        return self.image.copy()