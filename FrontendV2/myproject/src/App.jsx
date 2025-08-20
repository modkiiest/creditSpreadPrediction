import { useState } from 'react'
import reactLogo from './assets/react.svg'
import viteLogo from '/vite.svg'
import CreditSpreadDashboard from "./CreditSpreadDashboard.tsx";
import './App.css'

function App() {
  const [count, setCount] = useState(0)

  return (
    <>
      <div>

        <CreditSpreadDashboard />

      </div>

    </>
  )
}

export default App
