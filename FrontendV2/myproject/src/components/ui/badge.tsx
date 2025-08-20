import React from "react";
export const Badge = ({className, children, variant}: any) =>
  <span className={(variant==="secondary"?"bg-gray-200 ":"bg-gray-800 text-white ") + "px-2 py-1 rounded " + (className||"")}>{children}</span>;
