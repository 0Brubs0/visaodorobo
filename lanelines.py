import cv2
import numpy as np
import matplotlib.pyplot as plt
#vértice A:750, 400
#vértice B: 600, 720
#vértice C: 1100, 720
#    polygons = np.array([[(600, 400), (550, 650), (1280, 650)]])
#    polygons = np.array([[(-350,650), (820,650), (550, 400)]])

'''
        A
        
        
    B         C
'''  
def make_coordinates(image, line_parameters):
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1*(0.7))
    if slope == 0:
        slope = 0.01
    x1 = int((y1 - intercept)/slope)
    x2 = int((y2 - intercept)/slope)
    return np.array([x1, y1, x2, y2])

def avarege_slope_intercept(image, lines):
    left_fit = []
    right_fit = []
    if lines is None:
        return None
    
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x2 - x1 == 0:
            continue
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]
        if slope < 0:
            left_fit.append((slope, intercept))
        else:
            right_fit.append((slope, intercept))

    
    if len(left_fit) == 0 or len(right_fit) == 0:
        return None
    
    left_fit_average = np.average(left_fit, axis=0)
    right_fit_average = np.average(right_fit, axis=0)
    left_line = make_coordinates(image, left_fit_average)
    right_line = make_coordinates(image, right_fit_average)
    return np.array([left_line, right_line])

def canny(image): #diminuir o ruido da imagem
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #transformar em cinza antes pra ficar mais facil
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges

def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            # Garante que está em formato (4,)
            line = np.array(line).reshape(-1)
            if line.shape[0] != 4:
                continue

            # Extrai e converte em escalares float → int
            try:
                x1, y1, x2, y2 = map(float, line)
                if not all(map(np.isfinite, [x1, y1, x2, y2])):
                    continue
                cv2.line(
                    line_image,
                    (int(round(x1)), int(round(y1))),
                    (int(round(x2)), int(round(y2))),
                    (255, 0, 0),
                    10,
                )
            except Exception as e:
                print(f"[WARN] Linha ignorada (erro ao desenhar): {e}")
                continue
    return line_image



          
def region_of_interest(image):
    height = image.shape[0]
    polygons = np.array([[(-350,650), (820,650), (550, 400)]])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image
    
cap = cv2.VideoCapture('nD_16.mp4')
window_name = 'result'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
while(cap.isOpened()):
    ret, frame = cap.read() # Use 'ret' para verificar se a leitura foi bem-sucedida
    
    # Se 'ret' for False, o vídeo acabou ou houve um erro
    if not ret:
        print("Não foi possível ler o frame ou o vídeo terminou.")
        break

    edges = canny(frame)
    cropped_image = region_of_interest(edges)
    lines = cv2.HoughLinesP(cropped_image, 2, np.pi/180, 150, np.array([]), minLineLength=80, maxLineGap=10)
    avaraged_lines = avarege_slope_intercept(frame, lines)
    if avaraged_lines is not None:
        line_image = display_lines(frame, avaraged_lines)
    else:
        line_image = np.zeros_like(frame)
    
    # É importante checar se avaraged_lines não é None
    #line_image = display_lines(frame, avaraged_lines) 
    
    # Se avaraged_lines for None, line_image será apenas uma imagem preta
    # O addWeighted ainda funciona, mas você não verá linhas
    
    combo_image = cv2.addWeighted(frame, 0.8, line_image, 2, 2)
    
    cv2.imshow(window_name, combo_image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()