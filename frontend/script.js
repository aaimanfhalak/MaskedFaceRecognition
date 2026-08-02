const preview = document.getElementById("preview");

document.getElementById("imageInput").addEventListener("change", function(){

    preview.src = URL.createObjectURL(this.files[0]);

});

async function recognizeFace(){

    const image=document.getElementById("imageInput").files[0];

    if(!image){

        alert("Choose Image");

        return;

    }

    const formData=new FormData();

    formData.append("image",image);

    const response=await fetch("http://127.0.0.1:8000/recognize/",{

        method:"POST",

        body:formData

    });

    const data=await response.json();

    document.getElementById("result").textContent=
    JSON.stringify(data,null,4);

}