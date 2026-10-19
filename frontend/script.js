const video = document.getElementById("video")

let log = []

async function startCamera(){

const stream = await navigator.mediaDevices.getUserMedia({video:true})

video.srcObject = stream


}

