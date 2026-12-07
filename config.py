CAMERA_MODE = "dual"   

CAM_INDEX = 1          
CAM_INDEX_LEFT = 1     
CAM_INDEX_RIGHT = 2

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CAMERA_BACKEND = "dshow"   # "dshow" | "msmf" | "any"
CAMERA_FOURCC = "MJPG"     # "MJPG" (hemat bandwidth USB) | "YUY2" | None (default kamera)
CAMERA_FPS = 30            # minta fps ke kamera; None = default

SWAP_LR = False

CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 2.5   # ukur pakai penggaris! satuan cm -> semua hasil jadi cm

CALIB_DIR = "data/calib"              
PARAMS_FILE = "data/stereo_params.npz"
VIDEO_DIR = "data/videos"
OUTPUT_DIR = "output"

PROC_SCALE = 0.5            
SGBM_NUM_DISPARITIES = 64   
SGBM_BLOCK_SIZE = 5         

PERSON_SEG_MODE = "depth_bg"
PERSON_MIN_DIST_CM = 55.0
PERSON_MAX_DIST_CM = 280.0
DEPTH_BG_MARGIN = 2.5       

BG_FRAMES = 60
MIN_PERSON_AREA = 2000     
MIN_OBJECT_AREA = 150

OBJECT_HSV_LOWER = (96, 35, 130)
OBJECT_HSV_UPPER = (115, 90, 200)

SMOOTH_WINDOW = 15          

ASSUMED_DISTANCE_CM = 200.0

WINDOW_TITLE = "Proyek 2 PCV - Pengukuran Stereo Camera"


GT_DISTANCE_CM = 250.0          
GT_PERSON_HEIGHT_CM = 160.0
GT_OBJECT_LENGTH_CM = 25.0      
GT_OBJECT_WIDTH_CM = 19.0
GT_OBJECT_THICKNESS_CM = 1.0    
