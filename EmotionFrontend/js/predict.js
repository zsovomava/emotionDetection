export async function ImageClassifiation(imgElement) {
    let { faceMats, faceRects } = FindFaces(imgElement);

    if (faceMats.length === 0) {
        console.log("Nincs arc a képen.");
        return;
    }

    let formData = new FormData();
    for (let i = 0; i < faceMats.length; i++) {
        let resized = new cv.Mat();
        cv.resize(faceMats[i], resized, new cv.Size(48, 48), 0, 0, cv.INTER_AREA);
        
        let data = new Uint8Array(resized.data);
        let blob = new Blob([data], { type: "application/octet-stream" });
        formData.append("files", blob, `image_${i}.raw`);
        
        resized.delete();
    }
    
    faceMats.forEach(mat => mat.delete());

    try {
        const response = await fetch("http://127.0.0.1:5000/api/classify", {
            method: "POST",
            body: formData
        });

        const json = await response.json(); 
        const results = json.result;
        console.log(results);
        
        let emotionsForFaces = [];
        results.forEach(probabilities => {
            let maxIdx = probabilities.indexOf(Math.max(...probabilities));
            emotionsForFaces.push(maxIdx);
        });

        ColoringPicture(imgElement, faceRects, emotionsForFaces);
        console.log("Kép feldolgozva és színezve.");

    } catch (err) {
        console.error("Hiba a POST hívás közben:", err);
    }
}

function FindFaces(imgElement){
    let gray = new cv.Mat();
    cv.cvtColor(imgElement, gray, cv.COLOR_RGBA2GRAY, 0);
    
    let faces = new cv.RectVector();
    let faceCascade = new cv.CascadeClassifier();    
    faceCascade.load('haarcascade_frontalface_default.xml');

    let msize = new cv.Size(0, 0);
    faceCascade.detectMultiScale(gray, faces, 1.1, 3, 0, msize, msize);

    let faceMats = [];
    let faceRects = [];

    for (let i = 0; i < faces.size(); ++i) {
        let rect = faces.get(i);
        let faceMat = gray.roi(rect);
        faceMats.push(faceMat);
        faceRects.push({x: rect.x, y: rect.y, width: rect.width, height: rect.height});
    }
    
    gray.delete();
    
    return { faceMats, faceRects };
}

function ColoringPicture(image, facesPlace, emotions){
    for (let i = 0; i < facesPlace.length; i++) {
        let f = facesPlace[i];
        let emotion = emotions[i];

        if (!EmotionColors.hasOwnProperty(emotion)) {
            console.warn(`Unknown emotion: ${emotion}`);
            continue;
        }

        let colorInfo = EmotionColors[emotion];
        let color = colorInfo.color;
        let label = colorInfo.label;

        // Színes átlátszó overlay
        let roi = image.roi(new cv.Rect(f.x, f.y, f.width, f.height));
        let colorMat = new cv.Mat(roi.rows, roi.cols, roi.type(), color);
        cv.addWeighted(roi, 0.7, colorMat, 0.3, 0, roi);

        let fontSize = 0.7;
        let thickness = 1;
        let textHeight = fontSize * 25;
        
        let textX = f.x;
        let textY = f.y - 10;
        
        // Ha a felirat kilógna a kép tetejéről, tegyük alulra
        if (textY - textHeight < 0) {
            textY = f.y + f.height + textHeight + 10;
        }

        cv.putText(
            image,
            label,
            new cv.Point(textX, textY),
            cv.FONT_HERSHEY_SIMPLEX,
            fontSize,
            new cv.Scalar(255, 0, 0),
            thickness,
            cv.LINE_8
        );
    }

    return image;
}

const EmotionColors = Object.freeze({
    0: { color: new cv.Scalar(255, 0, 0), label: "Duhos" },        // Piros (BGR)
    1: { color: new cv.Scalar(128, 0, 128), label: "Undorodott" }, // Lila
    2: { color: new cv.Scalar(255, 255, 0), label: "Ijedt" },      // Sárga (BGR)
    3: { color: new cv.Scalar(0, 255, 0), label: "Boldog" },       // Zöld
    4: { color: new cv.Scalar(192, 192, 192), label: "Semleges" }, // Szürke
    5: { color: new cv.Scalar(0, 0, 255), label: "Szomoru" },      // Kék (BGR)
    6: { color: new cv.Scalar(0, 255, 255), label: "Meglepett" }   // Cián (BGR)
});