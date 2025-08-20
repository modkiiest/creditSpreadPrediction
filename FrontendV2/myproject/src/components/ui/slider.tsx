import React from "react";
export const Slider = ({value=[0], min=0, max=100, step=1, onValueChange}: any) => (
  <input type="range" min={min} max={max} step={step}
         value={value[0]} onChange={(e)=>onValueChange([Number(e.target.value)])}
         style={{width:"100%"}} />
);
