let session;

async function loadModel() {
    session = await ort.InferenceSession.create("model_fixed.onnx");
}

loadModel();

async function predict() {

    if (!session) {
        alert("Model is still loading...");
        return;
    }

    // City
    const cityCoords = document.getElementById("city").value.split(",");
    const lat = parseFloat(cityCoords[0]);
    const lon = parseFloat(cityCoords[1]);

    // Input
    const input = new Float32Array([
        parseFloat(f1.value),
        parseFloat(f2.value),
        parseFloat(f3.value),
        parseFloat(f4.value),
        parseFloat(f5.value),
        parseFloat(f6.value),
        lat,
        lon
    ]);

    if ([...input].some(isNaN)) {
        alert("Please fill in all fields with numbers.");
        return;
    }

    const tensor = new ort.Tensor("float32", input, [1, 8]);

    const results = await session.run({
        input: tensor
    });

    let price = results.output.data[0] * 100000;
    if (price < 0) price = 0;
   
    // Fix
    if (price < 0) price = 0;

    document.getElementById("result").innerText =
        "Estimated Price: $" + price.toFixed(2);
}